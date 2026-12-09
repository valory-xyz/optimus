# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2026 Valory AG
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# ------------------------------------------------------------------------------

"""Test the models.py module of the liquidity_trader_abci skill."""

# pylint: skip-file

import json
import tempfile
import time as time_module
from datetime import datetime
from time import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests
from eth_account import Account

from packages.valory.connections.x402.clients.mech_standard import (
    FACILITATOR_MECHS,
    MechStandardRouteUnavailableError,
    PAYMENT_TYPE_USDC,
)
from packages.valory.skills.liquidity_trader_abci.models import (
    CircuitBreakerState,
    Coingecko,
    CoingeckoRateLimiter,
    EndpointCircuitBreaker,
    Params,
    STANDARD_ROUTE_RETRY_SECS,
    SharedState,
)


def test_import() -> None:
    """Test that the models module can be imported."""
    import packages.valory.skills.liquidity_trader_abci.models  # noqa


class TestSharedState:
    """Test SharedState class."""

    def test_initialization(self) -> None:
        """Test SharedState initialization."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        assert state.in_flight_req is False
        assert state.strategy_to_filehash == {}
        assert state.strategies_executables == {}
        assert state.trading_type == ""
        assert state.selected_protocols == []
        assert state.request_count == 0
        assert state.req_to_callback == {}
        assert state.agent_reasoning == ""

    def test_x402_fields_have_defaults(self) -> None:
        """The x402 top-up fields exist on a freshly constructed SharedState.

        Regression for OPE-1940: these were attached dynamically on the first
        top-up attempt, so a stuck agent's state carried no trace of them and
        the funds-status reader could not tell "no deficit" from "never ran".
        """
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        assert state.x402_eth_deficit == 0
        assert state.sufficient_funds_for_x402_payments is False
        assert state.x402_funding_checked is False
        assert state.x402_eoa_sufficient is False
        assert state.x402_pot_checked is False

    def test_a_fresh_process_has_no_topup_check(self) -> None:
        """A restart forgets the last top-up check, so the next period checks."""
        state = SharedState(name="state", skill_context=MagicMock())
        assert state.last_topup_check is None

    def test_a_fresh_process_has_no_failed_top_up(self) -> None:
        """A restart counts no top-up as failed or in flight."""
        state = SharedState(name="state", skill_context=MagicMock())
        assert state.topup_failed_chains == set()
        assert state.topup_in_flight_chains == set()

    def test_chat_state_defaults(self) -> None:
        """A fresh SharedState has no stored loss limit and no pending chat write."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        assert state.max_loss_percentage is None
        assert state.latest_chat_write_request_id is None

    def test_strategy_state_defaults(self) -> None:
        """A fresh SharedState has not restored anything and holds no cache."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        assert state.strategy_state_restored is False
        assert state.consecutive_no_action_count == 0
        assert state.last_strategy_evaluation_time == 0.0
        assert state.strategy_coingecko_price_cache == {}

    def test_setup_success(self) -> None:
        """Test setup with valid strategies."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)

        mock_context.params.file_hash_to_strategies = {
            "hash1": "strategy_a",
            "hash2": "strategy_b",
        }
        mock_context.params.available_strategies = {
            "chain1": ["strategy_a", "strategy_b"]
        }

        with patch.object(type(state).__bases__[0], "setup"):
            state.setup()

        assert state.strategy_to_filehash == {
            "strategy_a": "hash1",
            "strategy_b": "hash2",
        }

    def test_setup_missing_strategy_raises(self) -> None:
        """Test setup raises ValueError when strategy is missing from executables."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)

        mock_context.params.file_hash_to_strategies = {"hash1": "strategy_a"}
        mock_context.params.available_strategies = {
            "chain1": ["strategy_a", "strategy_missing"]
        }

        with patch.object(type(state).__bases__[0], "setup"):
            with pytest.raises(ValueError, match="is not in the strategies"):
                state.setup()


class TestCoingeckoRateLimiter:
    """Test CoingeckoRateLimiter class."""

    def test_initialization(self) -> None:
        """Test initialization."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert limiter.limit == 30
        assert limiter.credits == 10000
        assert limiter.remaining_limit == 30
        assert limiter.remaining_credits == 10000

    def test_rate_limited_false(self) -> None:
        """Test rate_limited is False when remaining limit > 0."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert limiter.rate_limited is False

    def test_rate_limited_true(self) -> None:
        """Test rate_limited is True when remaining limit == 0."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_limit = 0
        assert limiter.rate_limited is True

    def test_no_credits_false(self) -> None:
        """Test no_credits is False when remaining credits > 0."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert limiter.no_credits is False

    def test_no_credits_true(self) -> None:
        """Test no_credits is True when remaining credits == 0."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_credits = 0
        assert limiter.no_credits is True

    def test_cannot_request_rate_limited(self) -> None:
        """Test cannot_request when rate limited."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_limit = 0
        assert limiter.cannot_request is True

    def test_cannot_request_no_credits(self) -> None:
        """Test cannot_request when no credits."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_credits = 0
        assert limiter.cannot_request is True

    def test_cannot_request_false(self) -> None:
        """Test cannot_request is False when both available."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert limiter.cannot_request is False

    def test_credits_reset_timestamp(self) -> None:
        """Test credits_reset_timestamp returns a valid UNIX timestamp."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        ts = limiter.credits_reset_timestamp
        assert isinstance(ts, int)
        assert ts > 0

    def test_can_reset_credits(self) -> None:
        """Test can_reset_credits when last request time is past reset."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        # Set last_request_time far in the future to pass credits_reset_timestamp
        limiter._last_request_time = limiter.credits_reset_timestamp + 1000
        assert limiter.can_reset_credits is True

    def test_can_reset_credits_false(self) -> None:
        """Test can_reset_credits is False normally."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert limiter.can_reset_credits is False

    def test_last_request_time(self) -> None:
        """Test last_request_time property."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        assert isinstance(limiter.last_request_time, float)

    def test_check_and_burn_success(self) -> None:
        """Test check_and_burn returns True and decreases limits."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        result = limiter.check_and_burn()
        assert result is True
        assert limiter.remaining_limit == 29
        assert limiter.remaining_credits == 9999

    def test_check_and_burn_rate_limited(self) -> None:
        """Test check_and_burn returns False when rate limited."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_limit = 0
        result = limiter.check_and_burn()
        assert result is False

    def test_check_and_burn_no_credits(self) -> None:
        """Test check_and_burn returns False when no credits."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_credits = 0
        result = limiter.check_and_burn()
        assert result is False

    def test_update_limits_after_time_passed(self) -> None:
        """Test _update_limits increases limit after time passed."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_limit = 10
        # Set last request time to 2 minutes ago
        limiter._last_request_time = time() - 120
        limiter._update_limits()
        # Should have increased by at least limit (capped at limit)
        assert limiter.remaining_limit == 30

    def test_update_limits_respects_cap(self) -> None:
        """Test _update_limits caps at limit."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_limit = 29
        limiter._last_request_time = time() - 120
        limiter._update_limits()
        assert limiter.remaining_limit == 30

    def test_update_limits_resets_credits_when_possible(self) -> None:
        """Test _update_limits resets credits when can_reset_credits is True."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        limiter._remaining_credits = 100
        # Set last request time far in the future to pass credits reset
        limiter._last_request_time = limiter.credits_reset_timestamp + 1000
        limiter._update_limits()
        assert limiter.remaining_credits == 10000

    def test_credits_reset_timestamp_december(self) -> None:
        """Test credits_reset_timestamp does not crash when month is December."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        dec_31 = datetime(2025, 12, 31, 23, 59, 59)
        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.datetime"
        ) as mock_dt:
            mock_dt.now.return_value = dec_31
            mock_dt.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)
            ts = limiter.credits_reset_timestamp
        assert isinstance(ts, int)
        assert ts > 0
        # The reset timestamp should correspond to January 1 of next year
        expected = datetime(2026, 1, 1)
        assert ts == int(expected.timestamp())

    def test_credits_reset_timestamp_non_december(self) -> None:
        """Test credits_reset_timestamp for a non-December month."""
        limiter = CoingeckoRateLimiter(limit=30, credits_=10000)
        june_15 = datetime(2025, 6, 15, 10, 0, 0)
        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.datetime"
        ) as mock_dt:
            mock_dt.now.return_value = june_15
            mock_dt.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)
            ts = limiter.credits_reset_timestamp
        assert isinstance(ts, int)
        expected = datetime(2025, 7, 1)
        assert ts == int(expected.timestamp())


class TestEndpointCircuitBreaker:
    """Tests for the EndpointCircuitBreaker state machine."""

    def test_starts_closed_and_allows_calls(self) -> None:
        """A fresh breaker is CLOSED and permits calls."""
        breaker = EndpointCircuitBreaker()
        assert breaker.state == CircuitBreakerState.CLOSED
        assert breaker.allow() is True

    def test_opens_after_threshold_failures(self) -> None:
        """Reaching the failure threshold transitions to OPEN."""
        breaker = EndpointCircuitBreaker(failure_threshold=3)
        for _ in range(3):
            breaker.on_failure()
        assert breaker.state == CircuitBreakerState.OPEN
        assert breaker.allow() is False

    def test_success_resets_failure_counter(self) -> None:
        """Successful calls reset the consecutive-failure count."""
        breaker = EndpointCircuitBreaker(failure_threshold=3)
        breaker.on_failure()
        breaker.on_failure()
        breaker.on_success()
        breaker.on_failure()
        breaker.on_failure()
        # Only 2 consecutive failures since last success
        assert breaker.state == CircuitBreakerState.CLOSED

    def test_open_transitions_to_half_open_after_cooldown(self) -> None:
        """Once recovery_timeout elapses, the next allow() call enters HALF_OPEN."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=2, recovery_timeout_seconds=0.01
        )
        breaker.on_failure()
        breaker.on_failure()
        assert breaker.state == CircuitBreakerState.OPEN
        time_module.sleep(0.02)
        assert breaker.allow() is True
        assert breaker.state == CircuitBreakerState.HALF_OPEN

    def test_half_open_allows_only_one_probe(self) -> None:
        """Once a probe is in flight, additional allow() calls are blocked."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.0
        )
        breaker.on_failure()
        # First allow() flips to HALF_OPEN and returns True
        assert breaker.allow() is True
        # Subsequent allow() calls are blocked until the probe resolves
        assert breaker.allow() is False

    def test_half_open_success_closes_breaker(self) -> None:
        """A successful probe transitions HALF_OPEN to CLOSED."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.0
        )
        breaker.on_failure()
        breaker.allow()  # OPEN -> HALF_OPEN
        breaker.on_success()
        assert breaker.state == CircuitBreakerState.CLOSED

    def test_half_open_failure_reopens_breaker(self) -> None:
        """A failed probe re-opens the breaker."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.0
        )
        breaker.on_failure()
        breaker.allow()  # OPEN -> HALF_OPEN
        breaker.on_failure()
        assert breaker.state == CircuitBreakerState.OPEN

    def test_half_open_wedged_probe_auto_reverts_to_open(self) -> None:
        """A probe that never reports back is auto-reverted to OPEN."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.05
        )
        breaker.on_failure()
        time_module.sleep(0.06)
        assert breaker.allow() is True
        assert breaker.state == CircuitBreakerState.HALF_OPEN
        assert breaker.allow() is False
        time_module.sleep(0.06)
        assert breaker.allow() is False
        assert breaker.state == CircuitBreakerState.OPEN

    def test_stale_probe_success_does_not_overwrite_reverted_open(self) -> None:
        """A late on_success after auto-revert must not silently re-close."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.05
        )
        breaker.on_failure()
        time_module.sleep(0.06)
        breaker.allow()  # OPEN -> HALF_OPEN
        time_module.sleep(0.06)
        breaker.allow()  # auto-revert: HALF_OPEN -> OPEN
        assert breaker.state == CircuitBreakerState.OPEN
        opened_at_before = breaker._opened_at
        # The slow probe finally reports success after the auto-revert.
        breaker.on_success()
        assert breaker.state == CircuitBreakerState.OPEN
        assert breaker._opened_at == opened_at_before

    def test_stale_probe_failure_does_not_extend_cooldown(self) -> None:
        """A late on_failure after auto-revert must not push opened_at forward."""
        breaker = EndpointCircuitBreaker(
            failure_threshold=1, recovery_timeout_seconds=0.05
        )
        breaker.on_failure()
        time_module.sleep(0.06)
        breaker.allow()
        time_module.sleep(0.06)
        breaker.allow()
        assert breaker.state == CircuitBreakerState.OPEN
        opened_at_before = breaker._opened_at
        breaker.on_failure()
        assert breaker._opened_at == opened_at_before


class TestSharedStateCircuitBreakers:
    """Tests for SharedState.get_circuit_breaker."""

    def test_returns_same_breaker_for_same_endpoint(self) -> None:
        """Repeated lookups for the same endpoint key return the same breaker."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        breaker_a = state.get_circuit_breaker("https://rpc.example.com")
        breaker_b = state.get_circuit_breaker("https://rpc.example.com")
        assert breaker_a is breaker_b

    def test_distinct_endpoints_get_distinct_breakers(self) -> None:
        """Different endpoint keys map to independent breakers."""
        mock_context = MagicMock()
        state = SharedState(name="state", skill_context=mock_context)
        breaker_a = state.get_circuit_breaker("https://a.example.com")
        breaker_b = state.get_circuit_breaker("https://b.example.com")
        assert breaker_a is not breaker_b


_STD_SAFE = "0x" + "11" * 20
_STD_KEY = "0x4c0883a69102937d6231471b5dbb6204fe5129617082792ae468d01a3f362318"
_OPTIMISM = FACILITATOR_MECHS["optimism"]


class _StandardFacilitator:
    """Answers the standard mech route; records every posted form.

    :param result: the delivered result, or ``None`` for a client-fault failure.
    :param served: whether the standard route is served at all.
    :param quoted_rate: what the /mech/coingecko route quotes per call, in
        base units; ``None`` leaves that route unanswered.
    """

    def __init__(
        self,
        result: Any,
        served: bool = True,
        quoted_rate: Optional[int] = None,
    ) -> None:
        self.result = result
        self.served = served
        self.quoted_rate = quoted_rate
        self.forms: List[Dict[str, str]] = []

    def send(self, request: requests.PreparedRequest) -> requests.Response:
        parts = urlsplit(str(request.url))
        response = requests.Response()
        response.status_code = 200
        payload: Dict[str, Any]
        if "/requester/" in parts.path:
            payload = {
                "chain_id": _OPTIMISM.chain_id,
                "marketplace_address": _OPTIMISM.marketplace_address,
                "mech_address": _OPTIMISM.mech_address,
                "payment_type": "0x" + _OPTIMISM.payment_type.hex(),
                "delivery_rates": {"coingecko": self.quoted_rate},
                "next_nonce": 0,
                "on_chain_nonce": 0,
                "balance": 10**9,
                "available": 10**9,
                "max_ttl_secs": 600,
            }
        elif not self.served:
            response.status_code = 404
            payload = {"error": "not_found", "detail": "no route"}
        elif parts.path.endswith("/send_signed_requests"):
            body = request.body
            text = body.decode() if isinstance(body, bytes) else str(body)
            form = dict(parse_qsl(text))
            self.forms.append(form)
            payload = {"request_id": form["request_id"]}
        elif self.result is None:
            payload = {
                "status": "failed",
                "fault": "client",
                "error": "upstream answered HTTP 404: coin not found",
                "delivery_rate": 2000,
            }
        else:
            payload = {
                "status": "ok",
                "response": {"result": self.result},
                "delivery_rate": 1000,
            }
        response._content = json.dumps(payload).encode("utf-8")
        return response

    def serving(self) -> Any:
        """Answer every HTTP call the requests stack sends.

        :return: the patch, as a context manager.
        """
        return patch.object(
            requests.adapters.HTTPAdapter,
            "send",
            lambda _adapter, request, **_kw: self.send(request),
        )


class TestCoingecko:
    """Test Coingecko class."""

    def _make_kwargs(self) -> dict:
        """Create kwargs for Coingecko initialization."""
        return {
            "token_price_endpoint": "/api/v3/simple/token_price",
            "coin_price_endpoint": "/api/v3/simple/price",
            "api_key": "test_key",
            "rate_limited_code": 429,
            "historical_price_endpoint": "/api/v3/coins/{coin}/history",
            "historical_market_data_endpoint": "/api/v3/coins/{coin}/market_chart",
            "chain_to_platform_id_mapping": json.dumps({"ethereum": "ethereum"}),
            "requests_per_minute": 30,
            "credits": 10000,
            "use_x402": False,
            "network_selector": "optimism",
            "mech_chain": "optimism",
            "coingecko_server_base_url": "https://api.coingecko.com",
            "coingecko_x402_server_base_url": "https://x402.example.com/{chain}",
            "coin_from_address_endpoint": "/api/v3/coins/{platform}/contract/{address}",
            "use_mech_facilitator": False,
            "mech_facilitator_base_url": "https://facilitator.example",
            "mech_max_delivery_rate": None,
            "mech_standard_route": False,
            "mech_facilitator_mech_addresses": "{}",
            "mech_facilitator_payment_types": "{}",
            "mech_delivery_rate_limit": None,
            "mech_marketplace_addresses": '{"optimism": "0xmarketplace"}',
            "mech_pre_deposit_floor": 150000,
            "mech_pre_deposit_target": 500000,
            "mech_pre_deposit_cap": 500000,
        }

    def test_pre_deposit_thresholds_are_read_as_integers(self) -> None:
        """Token amounts are base units, so they must never become floats."""
        cg = Coingecko(
            name="coingecko",
            skill_context=MagicMock(),
            **{**self._make_kwargs(), "mech_pre_deposit_floor": "150000"},
        )
        assert cg.mech_pre_deposit_floor == 150000
        assert isinstance(cg.mech_pre_deposit_floor, int)
        assert cg.mech_pre_deposit_target == 500000
        assert cg.mech_pre_deposit_cap == 500000

    @pytest.mark.parametrize(
        ("use_x402", "use_mech_facilitator", "expected"),
        [(True, True, True), (True, False, False), (False, True, False)],
    )
    def test_on_mech_path_needs_both_flags(
        self, use_x402: bool, use_mech_facilitator: bool, expected: bool
    ) -> None:
        """The facilitator flag does nothing while x402 is off."""
        kwargs = {
            **self._make_kwargs(),
            "use_x402": use_x402,
            "use_mech_facilitator": use_mech_facilitator,
        }
        cg = Coingecko(name="coingecko", skill_context=MagicMock(), **kwargs)
        assert cg.on_mech_path is expected

    def test_the_marketplace_is_read_per_chain(self) -> None:
        """Every address the top-up sends funds to resolves from this one."""
        cg = Coingecko(
            name="coingecko", skill_context=MagicMock(), **self._make_kwargs()
        )
        assert cg.mech_marketplace_addresses == {"optimism": "0xmarketplace"}

    def test_no_marketplace_configured_leaves_the_mapping_empty(self) -> None:
        """Left unset the deposit path has no trusted marketplace and skips."""
        kwargs = self._make_kwargs()
        kwargs.pop("mech_marketplace_addresses")
        cg = Coingecko(name="coingecko", skill_context=MagicMock(), **kwargs)
        assert cg.mech_marketplace_addresses == {}

    def test_pre_deposit_thresholds_default_to_no_top_up(self) -> None:
        """Left unset, the deposit path must ask for nothing rather than guess."""
        kwargs = self._make_kwargs()
        for name in (
            "mech_pre_deposit_floor",
            "mech_pre_deposit_target",
            "mech_pre_deposit_cap",
        ):
            kwargs.pop(name)
        cg = Coingecko(name="coingecko", skill_context=MagicMock(), **kwargs)
        assert cg.mech_pre_deposit_floor == 0
        assert cg.mech_pre_deposit_target == 0
        assert cg.mech_pre_deposit_cap == 0

    def test_initialization(self) -> None:
        """Test Coingecko initialization."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        assert cg.token_price_endpoint == "/api/v3/simple/token_price"
        assert cg.coin_price_endpoint == "/api/v3/simple/price"
        assert cg.api_key == "test_key"
        assert cg.rate_limited_code == 429
        assert cg.use_x402 is False
        assert cg.network_selector == "optimism"
        assert cg.mech_chain == "optimism"
        assert isinstance(cg.rate_limiter, CoingeckoRateLimiter)
        assert cg.chain_to_platform_id_mapping == {"ethereum": "ethereum"}

    def test_initialization_no_api_key(self) -> None:
        """Test Coingecko initialization without api_key."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        del kwargs["api_key"]
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        assert cg.api_key == ""

    def test_rate_limited_status_callback(self) -> None:
        """Test rate_limited_status_callback sets limit to 0."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        cg.rate_limited_status_callback()
        assert cg.rate_limiter._remaining_limit == 0
        mock_context.logger.error.assert_called_once()

    def test_request_success_non_x402(self) -> None:
        """Test request method without x402."""
        mock_context = MagicMock()
        mock_context.params.request_timeout = 20.0
        kwargs = self._make_kwargs()
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"price": 1.0}

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.requests.Session"
        ) as mock_session_cls:
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.return_value = mock_response
            mock_session_cls.return_value = mock_session

            success, data = cg.request("/test", {}, None)

        assert success is True
        assert data == {"price": 1.0}
        mock_session.get.assert_called_once_with(
            "https://api.coingecko.com/test", headers={}, timeout=20.0
        )

    def test_request_success_x402(self) -> None:
        """Test request method with x402."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"price": 1.0}

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.x402_requests"
        ) as mock_x402:
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.return_value = mock_response
            mock_x402.return_value = mock_session

            success, data = cg.request("/test", {}, MagicMock())

        assert success is True
        assert data == {"price": 1.0}

    def test_request_with_flag_off_uses_the_x402_session_and_proxy(self) -> None:
        """Default: the x402 session against the x402 proxy URL, unchanged."""
        mock_context = MagicMock()
        mock_context.params.request_timeout = 10.0
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"price": 1.0}

        with (
            patch(
                "packages.valory.skills.liquidity_trader_abci.models.x402_requests"
            ) as mock_x402,
            patch(
                "packages.valory.skills.liquidity_trader_abci.models.mech_requests"
            ) as mock_mech,
        ):
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.return_value = mock_response
            mock_x402.return_value = mock_session

            success, _ = cg.request("/test", {}, MagicMock())

        assert success is True
        mock_mech.assert_not_called()
        assert cg.paid_proxy_base_url == "https://x402.example.com/optimism"
        assert (
            mock_session.get.call_args.args[0]
            == "https://x402.example.com/optimism/test"
        )
        # Only the mech path gets the longer budget; this one is unchanged.
        assert mock_session.get.call_args.kwargs["timeout"] == 10.0

    def test_request_with_mech_flag_uses_a_mech_session_against_the_facilitator(
        self,
    ) -> None:
        """Mech path: chain and Safe follow mech_chain, not the x402 network selector."""
        mock_context = MagicMock()
        mock_context.params.request_timeout = 10.0
        mock_context.params.safe_contract_addresses = {
            "optimism": "0x" + "11" * 20,
            "gnosis": "0x" + "22" * 20,
        }
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        kwargs["use_mech_facilitator"] = True
        kwargs["mech_chain"] = "Gnosis"
        kwargs["mech_max_delivery_rate"] = 6000
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        signer = MagicMock()
        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"price": 1.0}

        with (
            patch(
                "packages.valory.skills.liquidity_trader_abci.models.mech_requests"
            ) as mock_mech,
            patch(
                "packages.valory.skills.liquidity_trader_abci.models.x402_requests"
            ) as mock_x402,
        ):
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.return_value = mock_response
            mock_mech.return_value = mock_session

            success, data = cg.request("/api/v3/simple/price", {}, signer)

        assert (success, data) == (True, {"price": 1.0})
        mock_x402.assert_not_called()
        mock_mech.assert_called_once_with(
            signer,
            safe_address="0x" + "22" * 20,
            chain="gnosis",
            api="coingecko",
            facilitator_base_url="https://facilitator.example",
            max_delivery_rate=6000,
            total_deadline_secs=cg.mech_request_timeout,
        )
        # Its own budget, and the adapter clamps each POST's read at it.
        assert cg.mech_request_timeout > float(mock_context.params.request_timeout)
        assert mock_session.get.call_args.kwargs["timeout"] == cg.mech_request_timeout
        assert cg.paid_proxy_base_url == "https://facilitator.example"
        assert mock_session.get.call_args.args[0] == (
            "https://facilitator.example/api/v3/simple/price"
        )

    def test_mech_session_is_built_once_and_kept_open_across_requests(self) -> None:
        """The mech session's replay memory only works if one session serves every call."""
        mock_context = MagicMock()
        mock_context.params.safe_contract_addresses = {"optimism": "0x" + "11" * 20}
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        kwargs["use_mech_facilitator"] = True
        kwargs["mech_max_delivery_rate"] = 6000
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"price": 1.0}

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.mech_requests"
        ) as mock_mech:
            mock_session = MagicMock()
            mock_session.get.return_value = mock_response
            mock_mech.return_value = mock_session

            first = cg.request("/api/v3/simple/price", {}, MagicMock())
            second = cg.request("/api/v3/simple/price", {}, MagicMock())

        assert first == second == (True, {"price": 1.0})
        mock_mech.assert_called_once()
        assert mock_session.get.call_count == 2
        mock_session.close.assert_not_called()

    def _standard_coingecko(self, **overrides: Any) -> Coingecko:
        """Build a Coingecko model on the standard mech route."""
        mock_context = MagicMock()
        mock_context.params.safe_contract_addresses = {"optimism": _STD_SAFE}
        kwargs = {
            **self._make_kwargs(),
            "use_x402": True,
            "use_mech_facilitator": True,
            "mech_standard_route": True,
            **overrides,
        }
        return Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

    def test_standard_route_sends_a_coingecko_tool_request(self) -> None:
        """A paid GET is signed as the coingecko tool's path-and-query prompt."""
        cg = self._standard_coingecko()
        fake = _StandardFacilitator('{"bitcoin": {"usd": 1}}')

        with fake.serving():
            success, data = cg.request(
                "/api/v3/simple/price?ids=bitcoin", {}, Account.from_key(_STD_KEY)
            )

        assert (success, data) == (True, {"bitcoin": {"usd": 1}})
        (form,) = fake.forms
        metadata = json.loads(form["ipfs_data"])
        assert metadata["tool"] == "coingecko"
        assert json.loads(metadata["prompt"]) == {
            "path": "api/v3/simple/price",
            "query": {"ids": "bitcoin"},
        }
        assert form["delivery_rate"] == "2000"
        assert form["sender"] == _STD_SAFE

    def test_standard_route_signs_the_configured_limit_and_mech(self) -> None:
        """The configured limit and facilitator mech reach the adapter."""
        mech = "0xcB55661502c8AB004Ab79C58974f1284d803b3Bf"
        cg = self._standard_coingecko(
            mech_delivery_rate_limit="3000",
            mech_facilitator_mech_addresses=json.dumps({"optimism": mech}),
        )

        session = cg.paid_session(Account.from_key(_STD_KEY))

        adapter = session.adapters["https://"]
        assert adapter.delivery_rate_limit == 3000
        assert adapter.mech_address == mech
        assert adapter.total_deadline_secs == cg.mech_request_timeout

    def test_standard_route_reports_a_failed_delivery(self) -> None:
        """A delivered failure is a failed call, not a price."""
        cg = self._standard_coingecko()
        fake = _StandardFacilitator(None)

        with fake.serving():
            success, data = cg.request(
                "/api/v3/coins/nope", {}, Account.from_key(_STD_KEY)
            )

        assert success is False
        assert "client fault" in data["exception"]

    def test_standard_route_signs_the_configured_payment_type(self) -> None:
        """A configured payment type reaches the adapter, whatever the key's case."""
        mech = "0x" + "77" * 20
        payment_type = PAYMENT_TYPE_USDC.hex()
        cg = self._standard_coingecko(
            mech_facilitator_mech_addresses=json.dumps({"Optimism": mech}),
            mech_facilitator_payment_types=json.dumps(
                {"OPTIMISM": "0x" + payment_type}
            ),
        )

        adapter = cg.paid_session(Account.from_key(_STD_KEY)).adapters["https://"]

        assert adapter.mech_address == mech
        assert adapter.payment_type == bytes.fromhex(payment_type)

    def test_another_mech_without_a_payment_type_fails_the_call(self) -> None:
        """A mech the client does not know needs its payment type configured."""
        cg = self._standard_coingecko(
            mech_facilitator_mech_addresses=json.dumps({"optimism": "0x" + "77" * 20})
        )

        success, data = cg.request(
            "/api/v3/simple/price", {}, Account.from_key(_STD_KEY)
        )

        assert success is False
        assert "payment type" in data["exception"]

    def test_an_unserved_standard_route_falls_back_for_an_hour(self) -> None:
        """A 404 on the standard route sends calls by /mech/coingecko until the pause ends."""
        cg = self._standard_coingecko()
        fake = _StandardFacilitator(None, served=False)
        legacy = MagicMock()
        legacy.get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"price": 1.0})
        )
        signer = Account.from_key(_STD_KEY)
        models_path = "packages.valory.skills.liquidity_trader_abci.models"

        with (
            fake.serving(),
            patch(f"{models_path}.mech_requests", return_value=legacy) as mock_mech,
            patch(f"{models_path}.monotonic", return_value=1000.0),
        ):
            assert cg.request("/api/v3/simple/price", {}, signer) == (
                True,
                {"price": 1.0},
            )
            assert cg.request("/api/v3/simple/price", {}, signer)[0] is True

        mock_mech.assert_called_once()
        assert legacy.get.call_count == 2
        assert cg._standard_route_paused_until == 1000.0 + STANDARD_ROUTE_RETRY_SECS
        with patch(
            f"{models_path}.monotonic",
            return_value=1000.0 + STANDARD_ROUTE_RETRY_SECS,
        ):
            assert cg._standard_route_in_use() is True

    def test_the_stand_in_route_is_held_to_the_standard_price(self) -> None:
        """The stand-in after a 404 signs no more than the standard route.

        A quote above the price the standard route signs is refused, so the
        detour cannot cost more than the route it replaces, whatever the
        wider /mech/coingecko cap allows.
        """
        cg = self._standard_coingecko(mech_max_delivery_rate=100000)
        fake = _StandardFacilitator(None, served=False, quoted_rate=6000)
        signer = Account.from_key(_STD_KEY)

        with fake.serving():
            success, data = cg.request("/api/v3/simple/price", {}, signer)
            cap = cg.paid_session(signer).adapters["https://"].max_delivery_rate

        assert cap == 2000
        assert success is False
        assert "6000 exceeds cap 2000" in data["exception"]

    def test_the_stand_in_route_is_held_to_the_configured_limit(self) -> None:
        """A configured limit is the price signed, so it bounds the stand-in."""
        cg = self._standard_coingecko(
            mech_max_delivery_rate=100000, mech_delivery_rate_limit=3000
        )
        fake = _StandardFacilitator(None, served=False, quoted_rate=6000)
        signer = Account.from_key(_STD_KEY)

        with fake.serving():
            success, data = cg.request("/api/v3/simple/price", {}, signer)
            cap = cg.paid_session(signer).adapters["https://"].max_delivery_rate

        assert cap == 3000
        assert success is False
        assert "6000 exceeds cap 3000" in data["exception"]

    def test_the_configured_cap_stands_with_the_standard_route_off(self) -> None:
        """With the standard route off, /mech/coingecko keeps its own cap."""
        cg = self._standard_coingecko(
            mech_standard_route=False, mech_max_delivery_rate=100000
        )

        session = cg.paid_session(Account.from_key(_STD_KEY))

        assert session.adapters["https://"].max_delivery_rate == 100000

    def test_a_404_with_the_standard_route_off_is_not_retried(self) -> None:
        """Only a refusal of the standard route switches routes."""
        cg = self._standard_coingecko(mech_standard_route=False)
        session = MagicMock()
        session.get.side_effect = MechStandardRouteUnavailableError(
            status_code=404, error="not_found", detail="no route"
        )

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.mech_requests",
            return_value=session,
        ) as mock_mech:
            success, data = cg.request("/api/v3/simple/price", {}, MagicMock())

        assert success is False
        assert "not_found" in data["exception"]
        mock_mech.assert_called_once()
        assert cg._standard_route_paused_until == 0.0

    def test_x402_session_is_closed_after_each_request(self) -> None:
        """Only the mech session is long-lived; an x402 session is per call."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)
        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"price": 1.0}

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.x402_requests"
        ) as mock_x402:
            mock_session = MagicMock()
            mock_session.get.return_value = mock_response
            mock_x402.return_value = mock_session

            assert cg.request("/api/v3/simple/price", {}, MagicMock()) == (
                True,
                {"price": 1.0},
            )

        mock_session.close.assert_called_once()

    def test_request_with_mech_flag_but_no_safe_reports_the_failure(self) -> None:
        """A missing Safe for the chain fails the call instead of signing for nobody."""
        mock_context = MagicMock()
        mock_context.params.safe_contract_addresses = {}
        kwargs = self._make_kwargs()
        kwargs["use_x402"] = True
        kwargs["use_mech_facilitator"] = True
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.mech_requests"
        ) as mock_mech:
            success, data = cg.request("/test", {}, MagicMock())

        assert success is False
        assert "no Safe address" in data["exception"]
        mock_mech.assert_not_called()

    def test_request_failure_status_code(self) -> None:
        """Test request method with non-OK status code."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.json.return_value = {"error": "rate limited"}

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.requests.Session"
        ) as mock_session_cls:
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.return_value = mock_response
            mock_session_cls.return_value = mock_session

            success, data = cg.request("/test", {}, None)

        assert success is False
        assert data == {"error": "rate limited"}

    def test_request_exception(self) -> None:
        """Test request method when exception occurs."""
        mock_context = MagicMock()
        kwargs = self._make_kwargs()
        cg = Coingecko(name="coingecko", skill_context=mock_context, **kwargs)

        with patch(
            "packages.valory.skills.liquidity_trader_abci.models.requests.Session"
        ) as mock_session_cls:
            mock_session = MagicMock()
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session.get.side_effect = Exception("connection error")
            mock_session_cls.return_value = mock_session

            success, data = cg.request("/test", {}, None)

        assert success is False
        assert "exception" in data


class TestParams:
    """Test Params class."""

    def _make_kwargs(self, tmpdir: str) -> dict:
        """Create kwargs for Params initialization (Params-specific fields only)."""
        return {
            "initial_assets": json.dumps({}),
            "safe_contract_addresses": json.dumps({}),
            "merkl_fetch_campaigns_args": json.dumps({}),
            "allowed_chains": ["ethereum"],
            "gas_reserve": json.dumps({"ethereum": "0.01"}),
            "apr_threshold": 5,
            "round_threshold": 10,
            "min_balance_multiplier": 2,
            "multisend_contract_addresses": json.dumps({}),
            "lifi_advance_routes_url": "https://lifi.example.com",
            "lifi_fetch_step_transaction_url": "https://lifi.example.com/step",
            "lifi_check_status_url": "https://lifi.example.com/status",
            "slippage_for_swap": 0.03,
            "x402_swap_slippage": 0.05,
            "slippage_tolerance": 0.01,
            "min_pool_entry_value_usd": 0.5,
            "reconcile_log_window_blocks": 10000,
            "reconcile_log_lookback_blocks": 302400,
            "reconcile_log_min_window_blocks": 500,
            "allowed_dexs": ["uniswap"],
            "balancer_vault_contract_addresses": json.dumps({}),
            "balancer_queries_contract_addresses": json.dumps({}),
            "uniswap_position_manager_contract_addresses": json.dumps({}),
            "chain_to_chain_key_mapping": json.dumps({}),
            "max_num_of_retries": 3,
            "waiting_period_for_status_check": 10,
            "reward_claiming_time_period": 86400,
            "merkl_distributor_contract_addresses": json.dumps({}),
            "intermediate_tokens": json.dumps({}),
            "lifi_fetch_tools_url": "https://lifi.example.com/tools",
            "merkl_user_rewards_url": "https://merkl.example.com/rewards",
            "chain_to_chain_id_mapping": json.dumps({}),
            "staking_token_contract_address": "0xstaking",
            "staking_activity_checker_contract_address": "0xchecker",
            "staking_threshold_period": 86400,
            "activity_target": 1,
            "activity_goal_target": 10,
            "mech_tool": "openai-gpt-4o-2024-08-06",
            "mech_request_prompt": "Optimus staking activity request.",
            "store_path": tmpdir,
            "assets_info_filename": "assets.json",
            "pool_info_filename": "pools.json",
            "portfolio_info_filename": "portfolio.json",
            "gas_cost_info_filename": "gas_costs.json",
            "whitelisted_assets_filename": "whitelisted.json",
            "funding_events_filename": "funding.json",
            "agent_performance_filename": "performance.json",
            "min_investment_amount": 100,
            "max_fee_percentage": 0.1,
            "max_gas_percentage": 0.05,
            "max_slippage_percentage": 0.1,
            "balancer_graphql_endpoints": json.dumps({}),
            "target_investment_chains": ["ethereum"],
            "staking_chain": "ethereum",
            "fund_requirements": {},
            "file_hash_to_strategies": json.dumps({}),
            "strategies_kwargs": json.dumps({}),
            "available_protocols": ["balancerPool"],
            "selected_hyper_strategy": "default",
            "dex_type_to_strategy": json.dumps({}),
            "default_acceptance_time": 3600,
            "max_pools": 5,
            "profit_threshold": 100,
            "loss_threshold": -50,
            "pnl_check_interval": 3600,
            "available_strategies": json.dumps({"ethereum": ["strategy_a"]}),
            "cleanup_freq": 10,
            "genai_api_key": "test_key",
            "genai_model": "test_model",
            "velodrome_router_contract_addresses": json.dumps({}),
            "velodrome_non_fungible_position_manager_contract_addresses": json.dumps(
                {}
            ),
            "service_registry_contract_addresses": json.dumps({}),
            "staking_subgraph_endpoints": json.dumps({}),
            "velodrome_slipstream_helper_contract_addresses": json.dumps({}),
            "velodrome_voter_contract_addresses": json.dumps({}),
            "velodrome_rewards_sugar_contract_addresses": json.dumps({}),
            "velo_token_contract_addresses": json.dumps({}),
            "aero_metarouter_contract_addresses": json.dumps({}),
            "aero_non_fungible_position_manager_contract_addresses": json.dumps({}),
            "aero_reward_token_contract_addresses": json.dumps({}),
            "safe_api_url": "https://safe.example.com",
            "safe_api_chain_slugs": json.dumps({"optimism": "oeth", "base": "base"}),
            "safe_api_timeout": 30,
            "mode_explorer_api_base_url": "https://mode.example.com",
            "mode_api_timeout": 30,
            "airdrop_started": False,
            "airdrop_contract_address": "0xairdrop",
            "use_x402": False,
            "x402_payment_requirements": json.dumps({}),
            "optimism_ledger_rpc": "https://optimism.rpc.example.com",
            "base_ledger_rpc": "https://base.rpc.example.com",
            "lifi_quote_to_amount_url": "https://lifi.example.com/quote",
            "request_timeout": 20.0,
            "tls_verify": True,
            "mode_conduit_explorer_url": "https://conduit.example.com/api/v2",
            "mode_native_explorer_url": "https://explorer.example.com/api",
            "skill_context": MagicMock(),
        }

    def test_initialization(self) -> None:
        """Test Params initialization with super().__init__ mocked."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)  # type: ignore[misc]
            assert params.apr_threshold == 5
            assert params.round_threshold == 10
            assert params.allowed_chains == ["ethereum"]
            assert params.slippage_for_swap == 0.03
            assert params.x402_swap_slippage == 0.05
            assert params.min_pool_entry_value_usd == 0.5
            assert params.reconcile_log_window_blocks == 10000
            assert params.reconcile_log_lookback_blocks == 302400
            assert params.reconcile_log_min_window_blocks == 500
            assert params.strategy_price_cache_ttl == 43200
            assert params.stoploss_threshold_multiplier == 0.43
            assert params.min_investment_amount == 100
            assert params.genai_api_key == "test_key"
            assert params.genai_model == "test_model"
            assert params.use_x402 is False
            assert params.activity_goal_target == 10

    def test_activity_goal_target_is_required(self) -> None:
        """The rounds goal default must be configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs.pop("activity_goal_target")
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(Exception):
                    params.__init__(**kwargs)

    def test_negative_activity_goal_target_raises(self) -> None:
        """A negative rounds goal would make every epoch's goal met at once."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["activity_goal_target"] = -1
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(ValueError, match="activity_goal_target"):
                    params.__init__(**kwargs)  # type: ignore[misc]

    def test_safe_api_chain_slugs_non_dict_raises(self) -> None:
        """Non-dict ``safe_api_chain_slugs`` (e.g. JSON list) fails at startup."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["safe_api_chain_slugs"] = json.dumps([])
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(ValueError, match="must be a JSON object"):
                    params.__init__(**kwargs)  # type: ignore[misc]

    def test_safe_api_chain_slugs_empty_string_raises(self) -> None:
        """Empty-string slug fails at startup with a chain-naming message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["safe_api_chain_slugs"] = json.dumps({"optimism": ""})
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(ValueError, match="non-empty"):
                    params.__init__(**kwargs)  # type: ignore[misc]

    def test_safe_api_chain_slugs_non_string_value_raises(self) -> None:
        """Non-string slug value (e.g. int) fails at startup."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["safe_api_chain_slugs"] = json.dumps({"optimism": 1})
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(ValueError, match="non-empty"):
                    params.__init__(**kwargs)  # type: ignore[misc]

    def test_initialization_with_stoploss_multiplier(self) -> None:
        """Test Params initialization with custom stoploss_threshold_multiplier."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["stoploss_threshold_multiplier"] = 0.5
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)  # type: ignore[misc]
            assert params.stoploss_threshold_multiplier == 0.5

    def test_initialization_with_tenderly_params(self) -> None:
        """Test Params initialization with tenderly params."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["tenderly_bundle_simulation_url"] = "https://tenderly.example.com"
            kwargs["tenderly_access_key"] = "key123"
            kwargs["tenderly_account_slug"] = "account"
            kwargs["tenderly_project_slug"] = "project"
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)  # type: ignore[misc]
            assert (
                params.tenderly_bundle_simulation_url == "https://tenderly.example.com"
            )
            assert params.tenderly_access_key == "key123"

    def test_initialization_without_tenderly_params(self) -> None:
        """Test Params initialization without tenderly params gives defaults."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)  # type: ignore[misc]
            assert params.tenderly_bundle_simulation_url == ""
            assert params.tenderly_access_key == ""
            assert params.tenderly_account_slug == ""
            assert params.tenderly_project_slug == ""

    def test_tls_verify_passes_through_when_true(self) -> None:
        """tls_verify=True from yaml is read into the Params attribute."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["tls_verify"] = True
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)
            assert params.tls_verify is True

    def test_tls_verify_can_be_disabled(self) -> None:
        """tls_verify honours an explicit False override."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs["tls_verify"] = False
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                params.__init__(**kwargs)
            assert params.tls_verify is False

    def test_tls_verify_missing_kwarg_raises(self) -> None:
        """Missing tls_verify in kwargs surfaces a config error via _ensure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            kwargs = self._make_kwargs(tmpdir)
            kwargs.pop("tls_verify", None)
            params = object.__new__(Params)
            with patch.object(Params.__bases__[0], "__init__", return_value=None):
                with pytest.raises(Exception):
                    params.__init__(**kwargs)

    def test_get_store_path_valid(self) -> None:
        """Test get_store_path with a valid path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            params = object.__new__(Params)
            mock_context = MagicMock()
            result = params.get_store_path(
                {"store_path": tmpdir, "skill_context": mock_context}
            )
            from pathlib import Path

            assert result == Path(tmpdir)

    def test_get_store_path_invalid(self) -> None:
        """Test get_store_path raises for invalid path."""
        params = object.__new__(Params)
        mock_context = MagicMock()
        with pytest.raises(ValueError, match="is not a directory"):
            params.get_store_path(
                {
                    "store_path": "/nonexistent/path/that/does/not/exist",
                    "skill_context": mock_context,
                }
            )
