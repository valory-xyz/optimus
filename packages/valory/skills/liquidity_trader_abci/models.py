# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2024-2026 Valory AG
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

"""This module contains the shared state for the abci skill of LiquidityTraderAbciApp."""

import json
import os
import threading
from datetime import datetime
from enum import Enum
from pathlib import Path
from time import monotonic, time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import requests
from aea.skills.base import Model, SkillContext
from eth_account import Account

from packages.valory.connections.x402.clients.mech import mech_requests
from packages.valory.connections.x402.clients.mech_standard import (
    FACILITATOR_MECHS,
    MechStandardRouteUnavailableError,
    TOOL_COINGECKO,
    default_limit,
    mech_standard_requests,
)
from packages.valory.connections.x402.clients.requests import x402_requests
from packages.valory.skills.abstract_round_abci.models import (
    BaseParams,
)
from packages.valory.skills.abstract_round_abci.models import (
    BenchmarkTool as BaseBenchmarkTool,
)
from packages.valory.skills.abstract_round_abci.models import Requests as BaseRequests
from packages.valory.skills.abstract_round_abci.models import (
    SharedState as BaseSharedState,
)
from packages.valory.skills.abstract_round_abci.models import (
    TypeCheckMixin,
)
from packages.valory.skills.liquidity_trader_abci.rounds import LiquidityTraderAbciApp
from packages.valory.skills.liquidity_trader_abci.utils.activity_goal import (
    is_non_negative_int,
)

HTTP_OK = [200, 201]
MINUTE_UNIX = 60

# Defaults for the per-endpoint circuit breaker. Tuned to skip a known-bad
# external endpoint for a recovery window instead of replaying the full
# retry sequence every FSM round.
CIRCUIT_BREAKER_FAILURE_THRESHOLD = 5
CIRCUIT_BREAKER_RECOVERY_SECONDS = 60.0
# How long mech calls use /mech/coingecko after the standard route answered 404.
STANDARD_ROUTE_RETRY_SECS = 3600.0


class CircuitBreakerState(Enum):
    """Circuit breaker lifecycle states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(Exception):
    """Raised when an endpoint's breaker is open and the call is short-circuited."""


class EndpointCircuitBreaker:
    """Per-endpoint circuit breaker.

    Starts CLOSED. After ``failure_threshold`` consecutive failures it opens
    and rejects calls for ``recovery_timeout_seconds``. Then it transitions
    to HALF_OPEN, allowing a single probe through. The probe's outcome
    decides whether to close (success) or re-open (failure).
    """

    def __init__(
        self,
        failure_threshold: int = CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        recovery_timeout_seconds: float = CIRCUIT_BREAKER_RECOVERY_SECONDS,
    ) -> None:
        """Initialize a CLOSED breaker."""
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout_seconds
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None
        self._half_open_at: Optional[float] = None
        self._state = CircuitBreakerState.CLOSED
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitBreakerState:
        """Return the current breaker state."""
        return self._state

    def allow(self) -> bool:
        """Return True if a call is permitted."""
        with self._lock:
            now = time()
            if self._state == CircuitBreakerState.CLOSED:
                return True
            if self._state == CircuitBreakerState.OPEN:
                if (
                    self._opened_at is not None
                    and (now - self._opened_at) >= self._recovery_timeout
                ):
                    self._state = CircuitBreakerState.HALF_OPEN
                    self._half_open_at = now
                    return True
                return False
            if (
                self._half_open_at is not None
                and (now - self._half_open_at) >= self._recovery_timeout
            ):
                self._state = CircuitBreakerState.OPEN
                self._opened_at = now
                self._half_open_at = None
            return False

    def on_success(self) -> None:
        """Record a successful call and close the breaker."""
        with self._lock:
            if self._state == CircuitBreakerState.OPEN:
                return
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.CLOSED
                self._opened_at = None
                self._half_open_at = None
            self._consecutive_failures = 0

    def on_failure(self) -> None:
        """Record a failed call. Opens the breaker once the threshold is hit."""
        with self._lock:
            if self._state == CircuitBreakerState.OPEN:
                return
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.OPEN
                self._opened_at = time()
                self._half_open_at = None
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._failure_threshold:
                self._state = CircuitBreakerState.OPEN
                self._opened_at = time()


class SharedState(BaseSharedState):
    """Keep the current shared state of the skill."""

    abci_app_cls = LiquidityTraderAbciApp

    def __init__(self, *args: Any, skill_context: SkillContext, **kwargs: Any) -> None:
        """Initialize the state."""
        super().__init__(*args, skill_context=skill_context, **kwargs)
        self.in_flight_req: bool = False
        self.strategy_to_filehash: Dict[str, str] = {}
        self.strategies_executables: Dict[str, Tuple[str, str]] = {}
        self.trading_type: str = ""
        self.selected_protocols: List[str] = []
        self.max_loss_percentage: Optional[float] = None
        self.latest_chat_write_request_id: Optional[str] = None
        # Lets the next chat prompt show a goal whose KV write is still delayed.
        self.activity_goal_target: Optional[int] = None
        self.latest_goal_write_request_id: Optional[str] = None
        # A chat goal the KV store did not take, reported in the next reply.
        self.failed_activity_goal_target: Optional[int] = None
        self.request_count: int = 0
        self.req_to_callback: Dict[str, Tuple[Callable, Dict[str, Any]]] = {}
        self.agent_reasoning: str = ""
        self._token_price_cache: Dict[Any, Any] = {}
        self._token_price_cache_ttl = 600
        # Strategy evaluation backoff state
        self.consecutive_no_action_count: int = 0
        self.last_strategy_evaluation_time: float = 0.0
        # Shared price cache passed to strategies via kwargs
        self.strategy_coingecko_price_cache: Dict[str, Any] = {}
        self.strategy_state_restored: bool = False
        # When each "<chain>:<token>" was last given to the non-whitelisted sweep.
        self.sweep_attempt_timestamps: Dict[str, float] = {}
        # Per-endpoint circuit breakers for external dependencies.
        self._endpoint_breakers: Dict[str, EndpointCircuitBreaker] = {}
        self._endpoint_breakers_lock = threading.Lock()
        # Staking-regime detection cache (new == RequesterActivityCheckerV2).
        # ``None`` means "not yet detected". Cached on the shared state (not on
        # the behaviour) so it survives behaviour re-instantiation within a
        # period; the activity-checker contract a service runs against does not
        # change without a Pearl restart, which resets this process. This field
        # MUST live on the live shared-state class — in the composed
        # ``optimus_abci`` app the instantiated ``SharedState`` subclasses this
        # one, so placing it here keeps it reachable via ``context.state``.
        self.staking_regime_is_new: Optional[bool] = None
        # x402 top-up state, read by the optimus_abci HTTP handler and
        # reported through /funds-status. Declared here for the same reason
        # as ``staking_regime_is_new`` above: the composed ``optimus_abci``
        # app instantiates a ``SharedState`` that subclasses this one, so a
        # field declared here is reachable via ``context.state``. Declaring
        # them with defaults (rather than attaching them dynamically on the
        # first top-up attempt) is what makes "the agent never reported a
        # deficit" distinguishable from "the agent reported no deficit".
        # ``sufficient_funds_for_x402_payments`` defaults to False because
        # unknown has always meant not sufficient: the handler's setup() sets
        # it False before the first background check, and its only reader
        # falls back to False when the attribute is missing.
        self.x402_eth_deficit: int = 0
        self.sufficient_funds_for_x402_payments: bool = False
        # True once a funding check has reported.
        self.x402_funding_checked: bool = False
        # The swap's own verdict on the EOA, kept apart from the chat flag.
        self.x402_eoa_sufficient: bool = False
        self.x402_pot_checked: bool = False
        # In memory, so a restart always checks.
        self.last_topup_check: Optional[int] = None
        # Chains with a top-up tx sent that has not settled yet.
        self.topup_in_flight_chains: Set[str] = set()
        # Chains whose latest top-up tx did not settle: their deficits are reported as read.
        self.topup_failed_chains: Set[str] = set()

    def get_circuit_breaker(self, endpoint: str) -> EndpointCircuitBreaker:
        """Get or create the circuit breaker for an endpoint key (e.g. RPC URL)."""
        with self._endpoint_breakers_lock:
            breaker = self._endpoint_breakers.get(endpoint)
            if breaker is None:
                breaker = EndpointCircuitBreaker()
                self._endpoint_breakers[endpoint] = breaker
            return breaker

    def setup(self) -> None:
        """Set up the model."""
        super().setup()
        params = self.context.params
        self.strategy_to_filehash = {
            value: key for key, value in params.file_hash_to_strategies.items()
        }
        strategy_exec = self.strategy_to_filehash.keys()
        # Extract all strategy values from the available_strategies dictionary
        available_strategies_list = [
            strategy
            for strategies in params.available_strategies.values()
            for strategy in strategies
        ]

        # Iterate over each strategy in the flattened list of available strategies
        for selected_strategy in available_strategies_list:
            if selected_strategy not in strategy_exec:
                raise ValueError(
                    f"The selected trading strategy {selected_strategy} "
                    f"is not in the strategies' executables {strategy_exec}."
                )


Requests = BaseRequests
BenchmarkTool = BaseBenchmarkTool


def _by_lower_chain(raw: Any) -> Dict[str, str]:
    """Parse a per-chain mapping, given as JSON or a dict, with lower-case keys.

    :param raw: the configured mapping.
    :return: the mapping keyed by lower-case chain name.
    """
    values = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    return {str(chain).lower(): value for chain, value in values.items()}


class CoingeckoRateLimiter:
    """Keeps track of the rate limiting for Coingecko."""

    def __init__(self, limit: int, credits_: int) -> None:
        """Initialize the Coingecko rate limiter."""
        self._limit = self._remaining_limit = limit
        self._credits = self._remaining_credits = credits_
        self._last_request_time = time()

    @property
    def limit(self) -> int:
        """Get the limit per minute."""
        return self._limit

    @property
    def credits(self) -> int:
        """Get the requests' cap per month."""
        return self._credits

    @property
    def remaining_limit(self) -> int:
        """Get the remaining limit per minute."""
        return self._remaining_limit

    @property
    def remaining_credits(self) -> int:
        """Get the remaining requests' cap per month."""
        return self._remaining_credits

    @property
    def last_request_time(self) -> float:
        """Get the timestamp of the last request."""
        return self._last_request_time

    @property
    def rate_limited(self) -> bool:
        """Check whether we are rate limited."""
        return self.remaining_limit == 0

    @property
    def no_credits(self) -> bool:
        """Check whether all the credits have been spent."""
        return self.remaining_credits == 0

    @property
    def cannot_request(self) -> bool:
        """Check whether we cannot perform a request."""
        return self.rate_limited or self.no_credits

    @property
    def credits_reset_timestamp(self) -> int:
        """Get the UNIX timestamp in which the Coingecko credits reset."""
        current_date = datetime.now()
        if current_date.month == 12:
            first_day_of_next_month = datetime(current_date.year + 1, 1, 1)
        else:
            first_day_of_next_month = datetime(
                current_date.year, current_date.month + 1, 1
            )
        return int(first_day_of_next_month.timestamp())

    @property
    def can_reset_credits(self) -> bool:
        """Check whether the Coingecko credits can be reset."""
        return self.last_request_time >= self.credits_reset_timestamp

    def _update_limits(self) -> None:
        """Update the remaining limits and the credits if necessary."""
        time_passed = time() - self.last_request_time
        limit_increase = int(time_passed / MINUTE_UNIX) * self.limit
        self._remaining_limit = min(self.limit, self.remaining_limit + limit_increase)
        if self.can_reset_credits:
            self._remaining_credits = self.credits

    def _burn_credit(self) -> None:
        """Use one credit."""
        self._remaining_limit -= 1
        self._remaining_credits -= 1
        self._last_request_time = time()

    def check_and_burn(self) -> bool:
        """Check whether we can perform a new request, and if yes, update the remaining limit and credits."""
        self._update_limits()
        if self.cannot_request:
            return False
        self._burn_credit()
        return True


class Coingecko(Model, TypeCheckMixin):
    """Coingecko configuration."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the Coingecko object."""
        self.token_price_endpoint: str = self._ensure(
            "token_price_endpoint", kwargs, str
        )
        self.coin_price_endpoint: str = self._ensure("coin_price_endpoint", kwargs, str)
        self.api_key: Optional[str] = kwargs.get("api_key", "")
        self.rate_limited_code: int = self._ensure("rate_limited_code", kwargs, int)
        self.historical_price_endpoint: str = self._ensure(
            "historical_price_endpoint", kwargs, str
        )
        self.historical_market_data_endpoint: str = self._ensure(
            "historical_market_data_endpoint", kwargs, str
        )
        self.chain_to_platform_id_mapping: Dict[str, str] = json.loads(
            self._ensure("chain_to_platform_id_mapping", kwargs, str)
        )
        limit: int = self._ensure("requests_per_minute", kwargs, int)
        credits_: int = self._ensure("credits", kwargs, int)
        self.rate_limiter = CoingeckoRateLimiter(limit, credits_)
        self.use_x402 = self._ensure("use_x402", kwargs, bool)
        self.network_selector = self._ensure("network_selector", kwargs, str)
        # The Safe that pays on the mech path; shared with the genai connection.
        self.mech_chain = self._ensure("mech_chain", kwargs, str)
        self.coingecko_server_base_url = self._ensure(
            "coingecko_server_base_url", kwargs, str
        )
        self.coingecko_x402_server_base_url = self._ensure(
            "coingecko_x402_server_base_url", kwargs, str
        ).format(chain=self.network_selector)
        # Only consulted when use_x402 is on.
        self.use_mech_facilitator = self._ensure("use_mech_facilitator", kwargs, bool)
        self.mech_facilitator_base_url = self._ensure(
            "mech_facilitator_base_url", kwargs, str
        )
        # The marketplace whose balance tracker holds the pre-deposit. Every
        # address the top-up sends funds to is resolved from this one, so it
        # is configured rather than reported.
        self.mech_marketplace_addresses: Dict[str, str] = json.loads(
            str(kwargs.pop("mech_marketplace_addresses", "{}"))
        )
        # Marketplace pre-deposit thresholds, in the payment token's base
        # units. The facilitator debits this pot rather than the Safe's own
        # balance, and only this agent can move funds between the two.
        # ``floor`` is when to act, ``target`` is what to reach, and ``cap``
        # bounds one top-up so a misconfiguration cannot drain the Safe.
        self.mech_pre_deposit_floor: int = int(kwargs.pop("mech_pre_deposit_floor", 0))
        self.mech_pre_deposit_target: int = int(
            kwargs.pop("mech_pre_deposit_target", 0)
        )
        self.mech_pre_deposit_cap: int = int(kwargs.pop("mech_pre_deposit_cap", 0))
        self.mech_max_delivery_rate: Optional[int] = kwargs.pop(
            "mech_max_delivery_rate", None
        )
        # The standard off-chain mech request; off, the facilitator's own
        # /mech/coingecko route.
        self.mech_standard_route: bool = bool(kwargs.pop("mech_standard_route", True))
        # The facilitator mech per chain, addressed by the standard route; its
        # on-chain payment type picks the pre-deposit pot.
        self.mech_facilitator_mech_addresses: Dict[str, str] = _by_lower_chain(
            kwargs.pop("mech_facilitator_mech_addresses", "{}")
        )
        # That mech's payment type per chain, hex; needed by the standard
        # route when the mech is not the client's built-in default.
        self.mech_facilitator_payment_types: Dict[str, str] = _by_lower_chain(
            kwargs.pop("mech_facilitator_payment_types", "{}")
        )
        # Until when paid calls skip the standard route after it answered 404.
        self._standard_route_paused_until: float = 0.0
        # The most one standard request may be charged, in the payment
        # asset's base units; ``None`` signs twice the expected price.
        limit = kwargs.pop("mech_delivery_rate_limit", None)
        self.mech_delivery_rate_limit: Optional[int] = (
            None if limit is None else int(limit)
        )
        # A call the facilitator served is charged whether or not we waited.
        self.mech_request_timeout: float = float(
            kwargs.pop("mech_request_timeout", 180.0)
        )
        self.coin_from_address_endpoint: str = self._ensure(
            "coin_from_address_endpoint", kwargs, str
        )
        # One session per route, or the adapter cannot replay an unresolved
        # request.
        self._mech_standard_session: Optional[requests.Session] = None
        self._mech_session: Optional[requests.Session] = None
        super().__init__(*args, **kwargs)

    def rate_limited_status_callback(self) -> None:
        """Callback when a rate-limited status is returned from the API."""
        self.context.logger.error(
            "Unexpected rate-limited status code was received from the Coingecko API! "
            "Setting the limit to 0 on the local rate limiter to partially address the issue. "
            "Please check whether the `Coingecko` overrides are set corresponding to the API's rules."
        )
        self.rate_limiter._remaining_limit = 0
        self.rate_limiter._last_request_time = time()

    @property
    def on_mech_path(self) -> bool:
        """Whether paid calls go through the mech facilitator.

        Both flags must be on: ``use_mech_facilitator`` alone does nothing
        while ``use_x402`` is off, as calls then use the free API.

        :return: True when paid calls are mech marketplace requests.
        """
        return self.use_x402 and self.use_mech_facilitator

    @property
    def paid_proxy_base_url(self) -> str:
        """Base URL paid CoinGecko calls are built on (x402 proxy or facilitator origin)."""
        if self.use_mech_facilitator:
            return self.mech_facilitator_base_url.rstrip("/")
        return self.coingecko_x402_server_base_url

    def paid_session(self, signer: Optional[Account]) -> requests.Session:
        """Return the session that pays for CoinGecko calls.

        :param signer: the agent EOA; the sole owner of the Safe on the mech path.
        :return: an x402 session, or a mech-marketplace session when enabled.
        """
        if not self.use_mech_facilitator:
            return x402_requests(account=signer)
        standard = self._standard_route_in_use()
        cached = self._mech_standard_session if standard else self._mech_session
        if cached is not None:
            return cached
        chain = self.mech_chain.lower()
        safe_address = self.context.params.safe_contract_addresses.get(chain)
        if not safe_address:
            raise ValueError(f"no Safe address configured for chain {chain!r}")
        if standard:
            self._mech_standard_session = mech_standard_requests(
                signer,
                safe_address=safe_address,
                chain=chain,
                api="coingecko",
                facilitator_base_url=self.mech_facilitator_base_url,
                delivery_rate_limit=self.mech_delivery_rate_limit,
                mech_address=self.mech_facilitator_mech_addresses.get(chain),
                payment_type=self._payment_type(chain),
                total_deadline_secs=self.mech_request_timeout,
            )
            return self._mech_standard_session
        self._mech_session = mech_requests(
            signer,
            safe_address=safe_address,
            chain=chain,
            api="coingecko",
            facilitator_base_url=self.mech_facilitator_base_url,
            max_delivery_rate=self._facilitator_route_rate_cap(chain),
            total_deadline_secs=self.mech_request_timeout,
        )
        return self._mech_session

    def _payment_type(self, chain: str) -> Optional[bytes]:
        """The configured payment type of the facilitator mech on ``chain``.

        :param chain: the lower-case chain name.
        :return: the 32-byte payment type, or None when not configured.
        """
        configured = self.mech_facilitator_payment_types.get(chain)
        if not configured:
            return None
        return bytes.fromhex(configured.removeprefix("0x"))

    def _standard_route_rate(self, chain: str) -> int:
        """The price one standard-route call signs on ``chain``, in base units.

        :param chain: the lower-case chain name, one of ``FACILITATOR_MECHS``.
        :return: the signed price.
        """
        if self.mech_delivery_rate_limit is not None:
            return self.mech_delivery_rate_limit
        payment_type = (
            self._payment_type(chain) or FACILITATOR_MECHS[chain].payment_type
        )
        return default_limit(TOOL_COINGECKO, payment_type)

    def _facilitator_route_rate_cap(self, chain: str) -> Optional[int]:
        """The most one /mech/coingecko call may be charged, in base units.

        A paused standard route leaves this one standing in for it, and the
        stand-in is held to the price that route signs, so the detour costs
        no more than the route it replaces. By then the chain has a known
        facilitator mech, since only a refusal from that route pauses it.

        :param chain: the lower-case chain name.
        :return: the cap, or None when none applies.
        """
        caps = [self.mech_max_delivery_rate]
        if self._standard_route_paused_until > 0.0:
            caps.append(self._standard_route_rate(chain))
        bounded = [cap for cap in caps if cap is not None]
        return min(bounded) if bounded else None

    def _standard_route_in_use(self) -> bool:
        """Whether the next mech call goes by the standard route.

        :return: True unless the route is off or paused after a 404.
        """
        return self.mech_standard_route and (
            monotonic() >= self._standard_route_paused_until
        )

    def _pause_standard_route(self, exc: Exception) -> bool:
        """Send mech calls by the /mech/coingecko route for a while.

        :param exc: why the standard route was refused.
        :return: False when the standard route was not in use, so the
            refusal came from elsewhere and is not retried.
        """
        if not self._standard_route_in_use():
            return False
        self.context.logger.warning(
            f"mech facilitator does not serve the standard route ({exc}); using "
            f"its /mech/coingecko route for {STANDARD_ROUTE_RETRY_SECS:.0f} s"
        )
        self._standard_route_paused_until = monotonic() + STANDARD_ROUTE_RETRY_SECS
        return True

    def request(
        self,
        endpoint: str,
        headers: Dict[str, str],
        x402_signer: Optional[Account],
    ) -> Tuple[bool, Dict]:
        """Make a request to the Coingecko Proxied API if x402."""
        url = (
            self.paid_proxy_base_url
            if self.use_x402
            else self.coingecko_server_base_url
        ) + endpoint
        try:
            if self.use_x402:
                session = self.paid_session(x402_signer)
            else:
                session = requests.Session()

            # The mech adapter clamps each POST's read at what is passed here.
            timeout = (
                self.mech_request_timeout
                if self.on_mech_path
                else self.context.params.request_timeout
            )
            try:
                try:
                    response = session.get(url, headers=headers, timeout=timeout)
                except MechStandardRouteUnavailableError as exc:
                    if not self._pause_standard_route(exc):
                        raise
                    session = self.paid_session(x402_signer)
                    response = session.get(url, headers=headers, timeout=timeout)
                success = response.status_code in HTTP_OK
                return success, response.json()
            finally:
                # The mech session lives on across calls; the others are per call.
                if not self.on_mech_path:
                    session.close()
        except Exception as exc:
            self.context.logger.error(f"Exception during request to {url}: {exc}")
            return False, {"exception": str(exc)}


class Params(BaseParams):
    """Parameters"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Init"""
        self.initial_assets = json.loads(self._ensure("initial_assets", kwargs, str))
        self.safe_contract_addresses = json.loads(
            self._ensure("safe_contract_addresses", kwargs, str)
        )
        self.merkl_fetch_campaigns_args = json.loads(
            self._ensure("merkl_fetch_campaigns_args", kwargs, str)
        )
        self.allowed_chains: List[str] = self._ensure(
            "allowed_chains", kwargs, List[str]
        )
        self.gas_reserve = json.loads(self._ensure("gas_reserve", kwargs, str))
        self.apr_threshold = self._ensure("apr_threshold", kwargs, int)
        self.round_threshold = self._ensure("round_threshold", kwargs, int)
        self.min_balance_multiplier = self._ensure(
            "min_balance_multiplier", kwargs, int
        )
        self.multisend_contract_addresses = json.loads(
            self._ensure("multisend_contract_addresses", kwargs, str)
        )
        self.lifi_advance_routes_url = self._ensure(
            "lifi_advance_routes_url", kwargs, str
        )
        self.lifi_fetch_step_transaction_url = self._ensure(
            "lifi_fetch_step_transaction_url", kwargs, str
        )
        self.lifi_check_status_url = self._ensure("lifi_check_status_url", kwargs, str)
        self.slippage_for_swap = self._ensure("slippage_for_swap", kwargs, float)
        # Own slippage: the tiny top-up swap is refused at the trading slippage.
        self.x402_swap_slippage = self._ensure("x402_swap_slippage", kwargs, float)
        self.slippage_tolerance = self._ensure("slippage_tolerance", kwargs, float)
        self.min_pool_entry_value_usd = self._ensure(
            "min_pool_entry_value_usd", kwargs, float
        )
        self.reconcile_log_window_blocks = self._ensure(
            "reconcile_log_window_blocks", kwargs, int
        )
        self.reconcile_log_lookback_blocks = self._ensure(
            "reconcile_log_lookback_blocks", kwargs, int
        )
        self.reconcile_log_min_window_blocks = self._ensure(
            "reconcile_log_min_window_blocks", kwargs, int
        )
        self.allowed_dexs: List[str] = self._ensure("allowed_dexs", kwargs, List[str])
        self.balancer_vault_contract_addresses = json.loads(
            self._ensure("balancer_vault_contract_addresses", kwargs, str)
        )
        self.balancer_queries_contract_addresses = json.loads(
            self._ensure("balancer_queries_contract_addresses", kwargs, str)
        )
        self.uniswap_position_manager_contract_addresses = json.loads(
            self._ensure("uniswap_position_manager_contract_addresses", kwargs, str)
        )
        self.chain_to_chain_key_mapping = json.loads(
            self._ensure("chain_to_chain_key_mapping", kwargs, str)
        )
        self.max_num_of_retries = self._ensure("max_num_of_retries", kwargs, int)
        self.waiting_period_for_status_check = self._ensure(
            "waiting_period_for_status_check", kwargs, int
        )
        self.reward_claiming_time_period = self._ensure(
            "reward_claiming_time_period", kwargs, int
        )
        self.merkl_distributor_contract_addresses = json.loads(
            self._ensure("merkl_distributor_contract_addresses", kwargs, str)
        )
        self.intermediate_tokens = json.loads(
            self._ensure("intermediate_tokens", kwargs, str)
        )
        self.lifi_fetch_tools_url = self._ensure("lifi_fetch_tools_url", kwargs, str)
        self.merkl_user_rewards_url = self._ensure(
            "merkl_user_rewards_url", kwargs, str
        )
        self.tenderly_bundle_simulation_url = kwargs.get(
            "tenderly_bundle_simulation_url", ""
        )
        self.tenderly_access_key = kwargs.get("tenderly_access_key", "")
        self.tenderly_account_slug = kwargs.get("tenderly_account_slug", "")
        self.tenderly_project_slug = kwargs.get("tenderly_project_slug", "")
        self.chain_to_chain_id_mapping = json.loads(
            self._ensure("chain_to_chain_id_mapping", kwargs, str)
        )
        self.staking_token_contract_address = self._ensure(
            "staking_token_contract_address", kwargs, str
        )
        self.staking_activity_checker_contract_address = self._ensure(
            "staking_activity_checker_contract_address", kwargs, str
        )
        self.staking_threshold_period = self._ensure(
            "staking_threshold_period", kwargs, int
        )
        # New-staking-regime (RequesterActivityCheckerV2) activity target: the
        # per-epoch number of mech-marketplace requests the agent works toward.
        # Independent of the on-chain liveness KPI (normalised to ~1 on the new
        # contracts). Optimus/Basius default: 1. Feeds ``is_activity_target_met``
        # in /healthcheck (the Pearl auto-run rotation signal).
        self.activity_target: int = self._ensure("activity_target", kwargs, int)
        # User-facing rounds goal per epoch; not activity_target.
        self.activity_goal_target: int = self._ensure(
            "activity_goal_target", kwargs, int
        )
        if not is_non_negative_int(self.activity_goal_target):
            raise ValueError(
                "activity_goal_target must be a whole number of rounds, 0 or "
                f"more; got {self.activity_goal_target!r}"
            )
        # The fixed tool string and static prompt the producer puts on the single
        # mech request fired to tick ``mapRequestCounts`` on the new regime. The
        # Response leg is composed (poll-then-discard); the response content is
        # discarded after polling — only the on-chain liveness tick matters — so
        # these only need to be a valid tool/prompt the configured priority mech
        # serves.
        self.store_path: Path = self.get_store_path(kwargs)
        self.assets_info_filename: str = self._ensure(
            "assets_info_filename", kwargs, str
        )
        self.pool_info_filename: str = self._ensure("pool_info_filename", kwargs, str)
        self.portfolio_info_filename: str = self._ensure(
            "portfolio_info_filename", kwargs, str
        )
        self.gas_cost_info_filename: str = self._ensure(
            "gas_cost_info_filename", kwargs, str
        )
        self.whitelisted_assets_filename: str = self._ensure(
            "whitelisted_assets_filename", kwargs, str
        )
        self.funding_events_filename: str = self._ensure(
            "funding_events_filename", kwargs, str
        )
        self.agent_performance_filename: str = self._ensure(
            "agent_performance_filename", kwargs, str
        )
        self.min_investment_amount = self._ensure("min_investment_amount", kwargs, int)
        self.max_fee_percentage = self._ensure("max_fee_percentage", kwargs, float)
        self.max_gas_percentage = self._ensure("max_gas_percentage", kwargs, float)
        # Stored as a FRACTION (0.1 == 10%), not a percent — multiplied by 100 at the
        # use-site. Matches max_fee_percentage / max_gas_percentage above.
        # NOTE: this gate bounds COMBINED value loss (fromAmountUSD - toAmountUSD), which
        # includes protocol/integrator fees as well as price impact, so it overlaps the
        # fee gate. Set it with max_fee_percentage + max_gas_percentage headroom in mind:
        # a route at the fee/gas limits already reports ~that much value loss here even at
        # zero price impact, so a value too close to those limits rejects otherwise-fine
        # routes. See check_if_route_is_profitable for the use-site.
        self.max_slippage_percentage = self._ensure(
            "max_slippage_percentage", kwargs, float
        )
        self.balancer_graphql_endpoints = json.loads(
            self._ensure("balancer_graphql_endpoints", kwargs, str)
        )
        self.target_investment_chains: List[str] = self._ensure(
            "target_investment_chains", kwargs, List[str]
        )
        self.staking_chain: Optional[str] = self._ensure(
            "staking_chain", kwargs, Optional[str]
        )
        # Same shape as the funds_manager skill's fund_requirements. The safe
        # topups double as mech-fee reserves: that portion of the safe balance
        # is excluded from investment so refills aren't invested away.
        self.fund_requirements: Dict[str, Any] = self._ensure(
            "fund_requirements", kwargs, Dict[str, Any]
        )
        self.file_hash_to_strategies = json.loads(
            self._ensure("file_hash_to_strategies", kwargs, str)
        )
        self.strategies_kwargs = json.loads(
            self._ensure("strategies_kwargs", kwargs, str)
        )
        self.available_protocols = self._ensure(
            "available_protocols", kwargs, List[str]
        )
        self.selected_hyper_strategy = self._ensure(
            "selected_hyper_strategy", kwargs, str
        )
        self.dex_type_to_strategy = json.loads(
            self._ensure("dex_type_to_strategy", kwargs, str)
        )
        self.default_acceptance_time = self._ensure(
            "default_acceptance_time", kwargs, int
        )
        self.max_pools = self._ensure("max_pools", kwargs, int)
        self.profit_threshold = self._ensure("profit_threshold", kwargs, int)
        self.loss_threshold = self._ensure("loss_threshold", kwargs, int)
        self.pnl_check_interval = self._ensure("pnl_check_interval", kwargs, int)
        self.available_strategies = json.loads(
            self._ensure("available_strategies", kwargs, str)
        )
        self.cleanup_freq = self._ensure("cleanup_freq", kwargs, int)
        self.genai_api_key = self._ensure("genai_api_key", kwargs, str)
        self.genai_model = self._ensure("genai_model", kwargs, str)
        self.velodrome_router_contract_addresses = json.loads(
            self._ensure("velodrome_router_contract_addresses", kwargs, str)
        )
        self.velodrome_non_fungible_position_manager_contract_addresses = json.loads(
            self._ensure(
                "velodrome_non_fungible_position_manager_contract_addresses",
                kwargs,
                str,
            )
        )
        self.service_registry_contract_addresses = json.loads(
            self._ensure("service_registry_contract_addresses", kwargs, str)
        )
        self.staking_subgraph_endpoints = json.loads(
            self._ensure("staking_subgraph_endpoints", kwargs, str)
        )
        self.velodrome_slipstream_helper_contract_addresses = json.loads(
            self._ensure("velodrome_slipstream_helper_contract_addresses", kwargs, str)
        )
        self.velodrome_voter_contract_addresses = json.loads(
            self._ensure("velodrome_voter_contract_addresses", kwargs, str)
        )
        self.velodrome_rewards_sugar_contract_addresses = json.loads(
            self._ensure("velodrome_rewards_sugar_contract_addresses", kwargs, str)
        )
        self.velo_token_contract_addresses = json.loads(
            self._ensure("velo_token_contract_addresses", kwargs, str)
        )
        self.aero_metarouter_contract_addresses = json.loads(
            self._ensure("aero_metarouter_contract_addresses", kwargs, str)
        )
        self.aero_non_fungible_position_manager_contract_addresses = json.loads(
            self._ensure(
                "aero_non_fungible_position_manager_contract_addresses", kwargs, str
            )
        )
        self.aero_reward_token_contract_addresses = json.loads(
            self._ensure("aero_reward_token_contract_addresses", kwargs, str)
        )
        # Root URL of the Safe Transaction Service the agent talks to.
        # Each fetcher derives its endpoint as
        # ``{safe_api_url}/{slug}/api/{version}/safes/{addr}/...`` where the
        # per-chain slug comes from ``safe_api_chain_slugs``.
        self.safe_api_url = self._ensure("safe_api_url", kwargs, str)
        self.safe_api_chain_slugs = json.loads(
            self._ensure("safe_api_chain_slugs", kwargs, str)
        )
        if not isinstance(self.safe_api_chain_slugs, dict):
            raise ValueError(
                "safe_api_chain_slugs must be a JSON object mapping chain "
                f"to slug; got {type(self.safe_api_chain_slugs).__name__}"
            )
        for chain, slug in self.safe_api_chain_slugs.items():
            if not isinstance(slug, str) or not slug:
                raise ValueError(
                    f"safe_api_chain_slugs[{chain!r}] must be a non-empty "
                    f"string; got {slug!r}"
                )
        self.safe_api_timeout = self._ensure("safe_api_timeout", kwargs, int)
        self.mode_explorer_api_base_url = self._ensure(
            "mode_explorer_api_base_url", kwargs, str
        )
        self.mode_api_timeout = self._ensure("mode_api_timeout", kwargs, int)
        self.airdrop_started = self._ensure("airdrop_started", kwargs, bool)
        self.airdrop_contract_address = self._ensure(
            "airdrop_contract_address", kwargs, str
        )
        self.use_x402 = self._ensure("use_x402", kwargs, bool)
        self.x402_payment_requirements = json.loads(
            self._ensure("x402_payment_requirements", kwargs, str)
        )
        self.optimism_ledger_rpc = self._ensure("optimism_ledger_rpc", kwargs, str)
        self.base_ledger_rpc = self._ensure("base_ledger_rpc", kwargs, str)
        self.lifi_quote_to_amount_url = self._ensure(
            "lifi_quote_to_amount_url", kwargs, str
        )
        self.tls_verify: bool = self._ensure("tls_verify", kwargs, bool)
        self.mode_conduit_explorer_url: str = self._ensure(
            "mode_conduit_explorer_url", kwargs, str
        )
        self.mode_native_explorer_url: str = self._ensure(
            "mode_native_explorer_url", kwargs, str
        )
        self.stoploss_threshold_multiplier = kwargs.get(
            "stoploss_threshold_multiplier", 0.43
        )
        self.strategy_backoff_base_seconds: int = kwargs.pop(
            "strategy_backoff_base_seconds", 1800
        )
        self.strategy_backoff_max_seconds: int = kwargs.pop(
            "strategy_backoff_max_seconds", 14400
        )
        # Pool-ranking price histories; the Velodrome CL band history is
        # capped at 1h separately.
        self.strategy_price_cache_ttl: int = kwargs.pop(
            "strategy_price_cache_ttl", 43200
        )
        super().__init__(*args, **kwargs)

    def get_store_path(self, kwargs: Dict) -> Path:
        """Get the path of the store."""
        path = self._ensure("store_path", kwargs, str)
        # check if path exists, and we can write to it
        if (
            not os.path.isdir(path)
            or not os.access(path, os.W_OK)
            or not os.access(path, os.R_OK)
        ):
            raise ValueError(
                f"Policy store path {path!r} is not a directory or is not writable."
            )
        return Path(path)
