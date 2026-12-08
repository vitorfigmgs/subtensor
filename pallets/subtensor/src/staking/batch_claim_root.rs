//! Batched root claiming (RaoFoundation/subtensor#3147).
//!
//! A root claim redeems a coldkey's owed fund shares on a validator's basket by selling
//! `owed / P` of every holding through that holding's pool. When many coldkeys claim from
//! the same validator, each of them pays for (and moves the price with) its own sale of
//! every row. This module lets coldkeys *subscribe* a claim instead: the subscriptions
//! queue per validator and are executed together, early in a block (`on_initialize`, after
//! the coinbase and before any user extrinsic), as one sale per row for the whole batch
//! ([`Pallet::redeem_basket_claim`]). The proceeds are split pro-rata to owed shares.
//!
//! Execution is gated on drand randomness so nobody can schedule a trade around it:
//! * **Main trigger** — in a block whose draw is `0 mod trigger_modulus`, every examined
//!   validator whose queue holds at least `min_participants` requests executes.
//! * **Fallback trigger** — every block also draws an index in `[0, fallback_modulus)`;
//!   the validator at that index executes regardless of its queue size, so a small queue
//!   still settles within `fallback_modulus` blocks on average.
//!
//! Requests are one-shot and FIFO: a batch consumes at most `max_participants_per_batch`
//! from the front of the queue, so a burst of subscriptions cannot push an earlier
//! subscriber back.

use super::claim_root::RootClaimOutcome;
use super::*;
use crate::weights::WeightInfo;
use frame_support::storage::{TransactionOutcome, with_transaction};
use frame_support::weights::Weight;
use sp_io::hashing::blake2_256;
use sp_runtime::DispatchError;
use sp_std::vec::Vec;
use substrate_fixed::types::I96F32;

/// Share of the maximum block weight that batch execution may use in one block.
pub const ROOT_CLAIM_BATCH_BLOCK_WEIGHT_PERCENT: u64 = 10;
/// Most validators the main trigger examines per block.
pub const ROOT_CLAIM_BATCH_MAX_VALIDATOR_SCAN: u32 = 64;
/// Queue slots one dequeue may examine per participant it wants. Slots left empty by
/// cancellations are skipped and paid for, but cannot stall a dequeue indefinitely.
const ROOT_CLAIM_BATCH_HOLE_SCAN_FACTOR: u32 = 2;
/// Domain separator for the drand-derived draws.
const ROOT_CLAIM_BATCH_DOMAIN: &[u8] = b"subtensor/root-claim-batch/v1";

/// What one validator's batch execution did, for weight accounting.
#[derive(Default)]
pub(crate) struct RootClaimBatchWork {
    /// Fund-level work (flush, row scans, sales, dust sweep, deferred sales).
    pub outcome: RootClaimOutcome,
    /// Requests consumed from the queue.
    pub consumed: u32,
    /// Queue slots examined (consumed requests plus skipped holes).
    pub slots_scanned: u32,
    /// Whether the batch got past its preconditions and consumed its queue.
    pub ran: bool,
}

impl<T: Config> Pallet<T> {
    // =========================================================================
    // Queue primitives. Every mutation of the four queue maps goes through these, so
    // `PendingRootClaims` and `PendingRootClaimQueue` stay in one-to-one correspondence,
    // `live` equals the number of occupied slots, and a validator is indexed exactly while
    // its queue is non-empty (checked by `check_root_claim_batch_invariants`).
    // =========================================================================

    /// Append `coldkey`'s request to the back of `hotkey`'s queue.
    pub(crate) fn enqueue_pending_root_claim(
        hotkey: &T::AccountId,
        coldkey: &T::AccountId,
        max_shares: Option<u64>,
        max_queue_len: u32,
    ) -> Result<(), Error<T>> {
        let mut state = PendingRootClaimQueueStates::<T>::get(hotkey);
        ensure!(state.live < max_queue_len, Error::<T>::RootClaimQueueFull);
        let seq = state.tail;
        // `tail` only grows while the queue is non-empty and resets when it drains, so
        // reaching u32::MAX needs four billion subscriptions without the queue ever
        // emptying. Refuse rather than wrap onto live slots.
        state.tail = seq.checked_add(1).ok_or(Error::<T>::RootClaimQueueFull)?;
        let was_empty = state.live == 0;
        state.live = state.live.saturating_add(1);

        PendingRootClaimQueue::<T>::insert(hotkey, seq, coldkey);
        PendingRootClaims::<T>::insert(
            hotkey,
            coldkey,
            PendingRootClaimRequest { seq, max_shares },
        );
        PendingRootClaimQueueStates::<T>::insert(hotkey, state);
        if was_empty {
            Self::index_root_claim_validator(hotkey);
        }
        Ok(())
    }

    /// Remove `coldkey`'s request from `hotkey`'s queue, wherever it sits.
    pub(crate) fn remove_pending_root_claim(
        hotkey: &T::AccountId,
        coldkey: &T::AccountId,
    ) -> Option<PendingRootClaimRequest> {
        let request = PendingRootClaims::<T>::take(hotkey, coldkey)?;
        PendingRootClaimQueue::<T>::remove(hotkey, request.seq);
        let mut state = PendingRootClaimQueueStates::<T>::get(hotkey);
        state.live = state.live.saturating_sub(1);
        if request.seq == state.head {
            state.head = state.head.saturating_add(1);
        }
        Self::store_root_claim_queue_state(hotkey, state);
        Some(request)
    }

    /// Pop up to `max` requests from the front of `hotkey`'s queue, skipping (and paying for)
    /// holes left by cancellations, examining at most `max * HOLE_SCAN_FACTOR` slots.
    /// Returns the requests in FIFO order and the number of slots examined.
    pub(crate) fn dequeue_pending_root_claims(
        hotkey: &T::AccountId,
        max: u32,
    ) -> (Vec<(T::AccountId, PendingRootClaimRequest)>, u32) {
        let mut state = PendingRootClaimQueueStates::<T>::get(hotkey);
        let scan_limit = max.saturating_mul(ROOT_CLAIM_BATCH_HOLE_SCAN_FACTOR);
        let mut out = Vec::new();
        let mut scanned: u32 = 0;
        let mut seq = state.head;
        while seq < state.tail && (out.len() as u32) < max && scanned < scan_limit {
            scanned = scanned.saturating_add(1);
            if let Some(coldkey) = PendingRootClaimQueue::<T>::take(hotkey, seq)
                && let Some(request) = PendingRootClaims::<T>::take(hotkey, &coldkey)
            {
                if request.seq == seq {
                    state.live = state.live.saturating_sub(1);
                    out.push((coldkey, request));
                } else {
                    // Unreachable while the primitives above are the only writers: the
                    // request points at another slot. Keep it where it says it is.
                    log::error!(
                        "root claim queue slot {seq} of {hotkey:?} disagrees with its request"
                    );
                    PendingRootClaims::<T>::insert(hotkey, &coldkey, request);
                }
            }
            seq = seq.saturating_add(1);
        }
        state.head = seq;
        Self::store_root_claim_queue_state(hotkey, state);
        (out, scanned)
    }

    /// Persist `state`, dropping the queue (and its validator index entry) once empty. An
    /// empty queue resets `head`/`tail`, so holes never outlive their queue.
    fn store_root_claim_queue_state(hotkey: &T::AccountId, state: RootClaimQueueState) {
        if state.live == 0 {
            // Every removal deletes its slot, so an empty queue has no slots left in
            // [head, tail): dropping the state resets both to zero.
            PendingRootClaimQueueStates::<T>::remove(hotkey);
            Self::unindex_root_claim_validator(hotkey);
        } else {
            PendingRootClaimQueueStates::<T>::insert(hotkey, state);
        }
    }

    fn index_root_claim_validator(hotkey: &T::AccountId) {
        if PendingRootClaimValidatorIndex::<T>::contains_key(hotkey) {
            return;
        }
        let n = PendingRootClaimValidatorCount::<T>::get();
        PendingRootClaimValidators::<T>::insert(n, hotkey);
        PendingRootClaimValidatorIndex::<T>::insert(hotkey, n);
        PendingRootClaimValidatorCount::<T>::put(n.saturating_add(1));
    }

    /// Swap-remove, keeping the index dense in `[0, count)` (same scheme as
    /// [`Self::maybe_remove_coldkey_index`]).
    fn unindex_root_claim_validator(hotkey: &T::AccountId) {
        let Some(idx) = PendingRootClaimValidatorIndex::<T>::take(hotkey) else {
            return;
        };
        let last = PendingRootClaimValidatorCount::<T>::get().saturating_sub(1);
        if idx != last
            && let Some(moved) = PendingRootClaimValidators::<T>::take(last)
        {
            PendingRootClaimValidators::<T>::insert(idx, &moved);
            PendingRootClaimValidatorIndex::<T>::insert(moved, idx);
        } else {
            PendingRootClaimValidators::<T>::remove(idx);
        }
        PendingRootClaimValidatorCount::<T>::put(last);
    }

    /// A coldkey with an announced or disputed coldkey swap may neither subscribe nor be
    /// paid by a batch: its funds are about to move (or are frozen).
    pub(crate) fn coldkey_swap_in_flight(coldkey: &T::AccountId) -> bool {
        ColdkeySwapAnnouncements::<T>::contains_key(coldkey)
            || ColdkeySwapDisputes::<T>::contains_key(coldkey)
    }

    // =========================================================================
    // Extrinsic bodies.
    // =========================================================================

    /// Declared weight of `subscribe_root_claim`: its own storage work, floored at 2% of a
    /// direct single-validator claim's declared weight. The batch's execution cost depends
    /// on how many others join, so it cannot be priced at subscription time; the floor makes
    /// spam subscriptions cost a fixed fraction of the claim they stand in for.
    pub fn subscribe_root_claim_weight() -> Weight {
        let claim = Self::root_claim_hotkey_declared_weight();
        let floor = Weight::from_parts(claim.ref_time() / 50, claim.proof_size() / 50);
        <T as Config>::WeightInfo::subscribe_root_claim().max(floor)
    }

    pub fn do_subscribe_root_claim(
        coldkey: T::AccountId,
        hotkey: T::AccountId,
        max_shares: Option<u64>,
    ) -> DispatchResult {
        let config = RootClaimBatchConfiguration::<T>::get();
        ensure!(config.enabled, Error::<T>::RootClaimBatchDisabled);
        Self::ensure_beta_basket_seed_idle()?;
        // The dispatch guard already blocks this call during a swap; checked here too so
        // the rule holds for any caller of this function.
        ensure!(
            !Self::coldkey_swap_in_flight(&coldkey),
            Error::<T>::ColdkeySwapAnnounced
        );
        ensure!(max_shares != Some(0), Error::<T>::RootClaimNothingOwed);
        ensure!(
            !PendingRootClaims::<T>::contains_key(&hotkey, &coldkey),
            Error::<T>::RootClaimAlreadySubscribed
        );
        // Only a coldkey with something to claim may take a queue slot. Accrued shares
        // cannot be conjured, so filling a queue costs real root stake that earned real
        // dividends, and every executed request burns that accrual.
        ensure!(
            Self::get_basket_owed_shares(&hotkey, &coldkey) > 0,
            Error::<T>::RootClaimNothingOwed
        );

        Self::enqueue_pending_root_claim(&hotkey, &coldkey, max_shares, config.max_queue_len)?;
        Self::deposit_event(Event::RootClaimSubscribed {
            hotkey,
            coldkey,
            max_shares,
        });
        Ok(())
    }

    pub fn do_unsubscribe_root_claim(
        coldkey: T::AccountId,
        hotkey: T::AccountId,
    ) -> DispatchResult {
        Self::remove_pending_root_claim(&hotkey, &coldkey)
            .ok_or(Error::<T>::RootClaimNotSubscribed)?;
        Self::deposit_event(Event::RootClaimUnsubscribed { hotkey, coldkey });
        Ok(())
    }

    pub fn do_set_root_claim_batch_config(config: RootClaimBatchConfig) -> DispatchResult {
        ensure!(config.is_valid(), Error::<T>::InvalidRootClaimBatchConfig);
        RootClaimBatchConfiguration::<T>::put(config);
        Self::deposit_event(Event::RootClaimBatchConfigSet { config });
        Ok(())
    }

    // =========================================================================
    // Per-block executor.
    // =========================================================================

    /// The batch draws for this block: a 32-byte seed from the newest stored drand pulse,
    /// or `None` when no pulse newer than the last one used is stored. Records the round, so
    /// a stalled beacon never re-rolls the same draw in later blocks.
    fn root_claim_batch_seed() -> Option<[u8; 32]> {
        let round = pallet_drand::LastStoredRound::<T>::get();
        if round <= LastRootClaimBatchDrandRound::<T>::get() {
            return None;
        }
        let pulse = pallet_drand::Pulses::<T>::get(round)?;
        LastRootClaimBatchDrandRound::<T>::put(round);
        Some(blake2_256(
            &(ROOT_CLAIM_BATCH_DOMAIN, round, pulse.randomness.as_slice()).encode(),
        ))
    }

    /// Three independent little-endian u64 draws from `seed`: main trigger, fallback
    /// index, main-scan start offset.
    fn root_claim_batch_draws(seed: &[u8; 32]) -> (u64, u64, u64) {
        let mut words = seed.chunks_exact(8).map(|chunk| {
            chunk
                .iter()
                .rev()
                .fold(0u64, |acc, byte| (acc << 8) | u64::from(*byte))
        });
        (
            words.next().unwrap_or_default(),
            words.next().unwrap_or_default(),
            words.next().unwrap_or_default(),
        )
    }

    /// The per-block weight budget for batch execution.
    pub fn root_claim_batch_block_budget() -> Weight {
        let max = <T as frame_system::Config>::BlockWeights::get().max_block;
        Weight::from_parts(
            max.ref_time()
                .saturating_mul(ROOT_CLAIM_BATCH_BLOCK_WEIGHT_PERCENT)
                .saturating_div(100),
            max.proof_size()
                .saturating_mul(ROOT_CLAIM_BATCH_BLOCK_WEIGHT_PERCENT)
                .saturating_div(100),
        )
    }

    /// Called from `on_initialize` right after the block step. Draws this block's triggers
    /// from drand and executes the selected validators' batches within
    /// [`Self::root_claim_batch_block_budget`]. Returns the weight used.
    pub fn process_root_claim_batches_block() -> Weight {
        let db = T::DbWeight::get();
        // Config, seed-migration cursor.
        let mut used = db.reads(2);
        let config = RootClaimBatchConfiguration::<T>::get();
        if !config.enabled
            || crate::migrations::migrate_seed_beta_basket::seed_beta_basket_v2_in_progress::<T>()
        {
            return used;
        }
        // LastStoredRound, LastRootClaimBatchDrandRound, Pulses, and the round write.
        used = used.saturating_add(db.reads_writes(3, 1));
        let Some(seed) = Self::root_claim_batch_seed() else {
            return used;
        };
        let count = PendingRootClaimValidatorCount::<T>::get();
        used = used.saturating_add(db.reads(1));
        if count == 0 {
            return used;
        }
        let (main_draw, fallback_draw, offset_draw) = Self::root_claim_batch_draws(&seed);

        // Pick candidates before executing anything: an execution that drains a queue
        // swap-removes its validator and would shift the indices under a running scan.
        let mut candidates: Vec<(T::AccountId, bool)> = Vec::new();
        if let Some(fallback_index) = fallback_draw.checked_rem(config.fallback_modulus)
            && fallback_index < u64::from(count)
        {
            used = used.saturating_add(db.reads(1));
            if let Some(hotkey) = PendingRootClaimValidators::<T>::get(fallback_index as u32) {
                candidates.push((hotkey, true));
            }
        }
        if main_draw.checked_rem(config.trigger_modulus) == Some(0) {
            let scan = count.min(ROOT_CLAIM_BATCH_MAX_VALIDATOR_SCAN);
            let start = offset_draw
                .checked_rem(u64::from(count))
                .unwrap_or_default() as u32;
            for step in 0..scan {
                if candidates.len() as u32 >= config.max_batches_per_block {
                    break;
                }
                let index = start
                    .saturating_add(step)
                    .checked_rem(count)
                    .unwrap_or_default();
                used = used.saturating_add(db.reads(2));
                let Some(hotkey) = PendingRootClaimValidators::<T>::get(index) else {
                    continue;
                };
                if candidates.iter().any(|(h, _)| *h == hotkey) {
                    continue;
                }
                if PendingRootClaimQueueStates::<T>::get(&hotkey).live >= config.min_participants {
                    candidates.push((hotkey, false));
                }
            }
        }

        let budget = Self::root_claim_batch_block_budget();
        let mut executed: u32 = 0;
        for (hotkey, fallback) in candidates {
            if executed >= config.max_batches_per_block {
                break;
            }
            let (ran, weight) = Self::try_execute_root_claim_batch(
                &hotkey,
                fallback,
                config.max_participants_per_batch,
                budget.saturating_sub(used),
            );
            used = used.saturating_add(weight);
            if ran {
                executed = executed.saturating_add(1);
            }
        }
        used
    }

    /// Size and run one validator's batch inside `remaining` weight. The batch is admitted
    /// only if its worst case fits: the claim envelope for this fund's rows (plus its pending
    /// dividend settlement) for the shared sale, and a per-participant envelope for each
    /// request taken. Returns whether it ran
    /// and the weight it actually used.
    pub(crate) fn try_execute_root_claim_batch(
        hotkey: &T::AccountId,
        fallback: bool,
        max_participants: u32,
        remaining: Weight,
    ) -> (bool, Weight) {
        let db = T::DbWeight::get();
        let deferred_origins = DeferredBasketRates::<T>::iter_prefix(hotkey).count() as u32;
        // The fund's rows are fixed for this execution (only the shared sale and the dust
        // sweep inside it touch them), so reserve the claim envelope for this fund's size
        // rather than the 130-row maximum, whose reservation alone would not fit the
        // block's batch budget.
        let rows = Self::get_basket_holdings(hotkey).len() as u32;
        let mut used = db.reads(
            u64::from(deferred_origins)
                .saturating_add(u64::from(rows))
                .saturating_add(1),
        );

        // Pending dividend settlement is priced by what is actually queued on this hotkey
        // (the full envelope once the queue exceeds its bound), not by the coldkey-wide
        // worst case a direct claim declares and then refunds.
        // A second row scan covers the re-plan after threshold filtering.
        let fund = Self::root_claim_weight_for_work(
            rows.saturating_add(1),
            super::BasketFlushWork::new(0, 0),
        )
        .saturating_add(<T as Config>::WeightInfo::claim_root_scan(rows))
        .saturating_add(Self::root_pending_dividend_weight_for(hotkey, true));
        let per = <T as Config>::WeightInfo::root_claim_batch_participant(deferred_origins);
        let Some(spare) = remaining
            .checked_sub(&used)
            .and_then(|r| r.checked_sub(&fund))
        else {
            return (false, used);
        };
        let fit = |have: u64, need: u64| -> u64 { have.checked_div(need).unwrap_or(u64::MAX) };
        let fits =
            fit(spare.ref_time(), per.ref_time()).min(fit(spare.proof_size(), per.proof_size()));
        let take = u64::from(max_participants).min(fits) as u32;
        if take == 0 {
            return (false, used);
        }

        let work = Self::execute_root_claim_batch(hotkey, take, fallback);
        used = used
            .saturating_add(Self::root_claim_actual_weight(1, 0, &work.outcome))
            .saturating_add(per.saturating_mul(u64::from(work.consumed)))
            // Each examined slot: queue take, request take; plus the state row.
            .saturating_add(
                db.reads_writes(
                    u64::from(work.slots_scanned)
                        .saturating_mul(2)
                        .saturating_add(1),
                    u64::from(work.slots_scanned)
                        .saturating_mul(2)
                        .saturating_add(1),
                ),
            );
        (work.ran, used)
    }

    /// One participant's per-coldkey settlement before the shared sale: settle deferred
    /// debts, pay deferred dividends, and compute the fund shares this request redeems.
    /// Returns `(deferred_tao, deferred_rows, owed_shares)`.
    fn root_claim_batch_prelude(
        hotkey: &T::AccountId,
        coldkey: &T::AccountId,
        max_shares: Option<u64>,
    ) -> Result<(u64, u32, u64), DispatchError> {
        Self::settle_deferred_debts(hotkey, coldkey)?;
        let (deferred_tao, deferred_rows) = Self::claim_deferred_dividends(hotkey, coldkey, false)?;
        let mut owed = Self::get_basket_owed_shares(hotkey, coldkey);
        if let Some(cap) = max_shares {
            owed = owed.min(cap);
        }
        if owed > 0 {
            Self::ensure_staking_hotkeys_can_grow(coldkey, hotkey)?;
        }
        Ok((deferred_tao, deferred_rows, owed))
    }

    /// Execute up to `max_participants` queued requests on `hotkey` as one fund-level sale.
    ///
    /// Preconditions that do not depend on the participants (fund within the claim row
    /// envelope, pending dividend credits flushed) are checked **before** the queue is
    /// touched, so a validator that cannot settle right now keeps its queue for a later
    /// trigger. Past that point the requests are consumed whatever happens: a participant
    /// whose own settlement fails is dropped (its rollback is isolated), and a failed shared
    /// sale rolls back without burning any shares. Nothing is ever paid out that was not
    /// redeemed; a dropped participant keeps its full entitlement for a direct claim.
    pub(crate) fn execute_root_claim_batch(
        hotkey: &T::AccountId,
        max_participants: u32,
        fallback: bool,
    ) -> RootClaimBatchWork {
        let mut work = RootClaimBatchWork::default();
        if !Self::root_claim_hotkey_fits_declared_budget(hotkey) {
            return work;
        }
        let (flush_work, _, flush_completed) = Self::flush_basket_deposits_for_hotkey(hotkey);
        work.outcome.flush = flush_work;
        if !flush_completed {
            return work;
        }

        let (requests, scanned) = Self::dequeue_pending_root_claims(hotkey, max_participants);
        work.ran = true;
        work.consumed = requests.len() as u32;
        work.slots_scanned = scanned;

        // --- Per-participant settlement, each in its own transaction.
        let mut claimants: Vec<(T::AccountId, u64)> = Vec::new();
        let mut paid: Vec<T::AccountId> = Vec::new();
        for (coldkey, request) in requests {
            if Self::coldkey_swap_in_flight(&coldkey) {
                continue;
            }
            let settled = with_transaction(|| {
                match Self::root_claim_batch_prelude(hotkey, &coldkey, request.max_shares) {
                    Ok(done) => TransactionOutcome::Commit(Ok(done)),
                    Err(error) => TransactionOutcome::Rollback(Err(error)),
                }
            });
            match settled {
                // Deferred-dividend sales are priced by the per-participant envelope
                // (`root_claim_batch_participant(D)`), not by the shared outcome.
                Ok((deferred_tao, _deferred_rows, owed)) => {
                    work.outcome.tao = work.outcome.tao.saturating_add(deferred_tao);
                    if deferred_tao > 0 {
                        paid.push(coldkey.clone());
                    }
                    if owed > 0 {
                        claimants.push((coldkey, owed));
                    }
                }
                Err(error) => {
                    log::debug!(
                        "batched root claim dropped participant {coldkey:?} on {hotkey:?}: {error:?}"
                    );
                }
            }
        }

        // --- The shared sale.
        let redeemed = claimants.len() as u32;
        let mut failed = false;
        if !claimants.is_empty() {
            match Self::redeem_root_claim_batch(hotkey, claimants, &mut work.outcome) {
                Ok(payouts) => {
                    for (coldkey, tao) in payouts {
                        if tao > 0 {
                            work.outcome.tao = work.outcome.tao.saturating_add(tao);
                            if !paid.contains(&coldkey) {
                                paid.push(coldkey);
                            }
                        }
                    }
                }
                Err(error) => {
                    log::warn!("batched root claim sale failed on {hotkey:?}: {error:?}");
                    failed = true;
                }
            }
        }

        for coldkey in paid.iter() {
            Self::maybe_add_coldkey_index(coldkey);
        }

        if failed {
            Self::deposit_event(Event::RootClaimBatchFailed {
                hotkey: hotkey.clone(),
                consumed: work.consumed,
            });
        } else {
            Self::deposit_event(Event::RootClaimBatchExecuted {
                hotkey: hotkey.clone(),
                consumed: work.consumed,
                redeemed,
                tao: work.outcome.tao.into(),
                fallback,
            });
        }
        work
    }

    /// The shared sale for settled `claimants` (each `owed > 0`, distinct coldkeys).
    ///
    /// Mirrors the single-claim path in [`Self::root_claim_for_hotkey`] with the batch as the
    /// claimant: sweep dust once, plan once at the aggregate, and apply the claim threshold
    /// to each participant's own estimated payout. A participant below the threshold (or
    /// estimated at zero) is left out of the sale and keeps its entitlement, exactly as a
    /// direct claim of theirs would have been a no-op. Returns each redeemed claimant's TAO.
    fn redeem_root_claim_batch(
        hotkey: &T::AccountId,
        mut claimants: Vec<(T::AccountId, u64)>,
        outcome: &mut RootClaimOutcome,
    ) -> Result<Vec<(T::AccountId, u64)>, DispatchError> {
        let shares_total: u64 = BasketShares::<T>::get(hotkey);
        if shares_total == 0 {
            // Fund drained: nothing realizable; watermarks stay so the shares pay out later.
            return Ok(Vec::new());
        }
        let owed_of = |claimants: &[(T::AccountId, u64)]| -> Result<u64, DispatchError> {
            claimants
                .iter()
                .try_fold(0u64, |acc, (_, owed)| acc.checked_add(*owed))
                .ok_or_else(|| sp_runtime::ArithmeticError::Overflow.into())
        };
        let owed_total = owed_of(&claimants)?;
        // Each participant's owed is bounded by its share of the outstanding fund, so the
        // sum cannot exceed it while the share accounting is sound. Refuse rather than
        // redeem more than exists if it ever does.
        ensure!(
            owed_total <= shares_total,
            sp_runtime::ArithmeticError::Underflow
        );

        outcome.swept = outcome
            .swept
            .saturating_add(Self::consolidate_dust_basket_holdings(hotkey));
        let holdings = Self::get_basket_holdings(hotkey);
        outcome.rows = outcome.rows.saturating_add(holdings.len() as u32);
        let mut valued = Self::plan_basket_claim_rows(holdings.clone(), owed_total, shares_total)?;

        let has_terminal_garbage = valued.iter().any(|row| row.terminal_garbage);
        let threshold = RootClaimableThreshold::<T>::get(NetUid::ROOT);
        let before = claimants.len();
        claimants.retain(|(_, owed)| {
            let estimated = Self::basket_claim_estimated_payout(&valued, *owed, shares_total);
            has_terminal_garbage
                || (estimated > 0 && I96F32::saturating_from_num(estimated) >= threshold)
        });
        if claimants.is_empty() {
            return Ok(Vec::new());
        }
        if claimants.len() != before {
            // Dust classification depends on the aggregate slice: re-plan at the new one.
            let owed_total = owed_of(&claimants)?;
            outcome.rows = outcome.rows.saturating_add(holdings.len() as u32);
            valued = Self::plan_basket_claim_rows(holdings, owed_total, shares_total)?;
        }

        let payouts = Self::redeem_basket_claim(
            hotkey,
            &claimants,
            shares_total,
            &valued,
            &mut outcome.realized,
        )?;
        Ok(claimants
            .into_iter()
            .map(|(coldkey, _)| coldkey)
            .zip(payouts)
            .collect())
    }

    /// Structural invariants of the batch-claim queues (used by `try-state` and tests).
    #[cfg(any(feature = "try-runtime", test))]
    pub fn check_root_claim_batch_invariants() -> Result<(), sp_runtime::TryRuntimeError> {
        use frame_support::ensure as ensure_ok;
        let count = PendingRootClaimValidatorCount::<T>::get();
        let mut indexed: u32 = 0;
        for (index, hotkey) in PendingRootClaimValidators::<T>::iter() {
            ensure_ok!(index < count, "root claim validator index out of range");
            ensure_ok!(
                PendingRootClaimValidatorIndex::<T>::get(&hotkey) == Some(index),
                "root claim validator index not bijective"
            );
            ensure_ok!(
                PendingRootClaimQueueStates::<T>::get(&hotkey).live > 0,
                "indexed validator has an empty queue"
            );
            indexed = indexed.saturating_add(1);
        }
        ensure_ok!(indexed == count, "root claim validator count drift");
        for (hotkey, state) in PendingRootClaimQueueStates::<T>::iter() {
            ensure_ok!(state.live > 0, "stored empty root claim queue state");
            ensure_ok!(
                PendingRootClaimValidatorIndex::<T>::contains_key(&hotkey),
                "non-empty queue not indexed"
            );
            let mut live: u32 = 0;
            for (seq, coldkey) in PendingRootClaimQueue::<T>::iter_prefix(&hotkey) {
                ensure_ok!(
                    seq >= state.head && seq < state.tail,
                    "root claim queue slot outside [head, tail)"
                );
                ensure_ok!(
                    PendingRootClaims::<T>::get(&hotkey, &coldkey).map(|r| r.seq) == Some(seq),
                    "root claim queue slot without matching request"
                );
                live = live.saturating_add(1);
            }
            ensure_ok!(live == state.live, "root claim queue live count drift");
        }
        for (hotkey, _, request) in PendingRootClaims::<T>::iter() {
            ensure_ok!(
                PendingRootClaimQueue::<T>::contains_key(&hotkey, request.seq),
                "root claim request without queue slot"
            );
        }
        Ok(())
    }
}
