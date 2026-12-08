#![allow(clippy::expect_used, clippy::unwrap_used, clippy::indexing_slicing)]
//! Batched root claiming (RaoFoundation/subtensor#3147).

use super::claim_root::{
    flush_baskets, fund_pool, fund_shares, register_on_root, root_stake_of, zero_claim_threshold,
};
use crate::tests::mock::*;
use crate::{
    BasketClaimed, BasketShares, ColdkeySwapAnnouncements, Error, Event,
    LastRootClaimBatchDrandRound, PendingRootClaimQueueStates, PendingRootClaimRequest,
    PendingRootClaimValidatorCount, PendingRootClaimValidatorIndex, PendingRootClaimValidators,
    PendingRootClaims, RootClaimBatchConfig, RootClaimBatchConfiguration, RootClaimQueueState,
    RootClaimableThreshold,
};
use frame_support::pallet_prelude::Weight;
use frame_support::{BoundedVec, assert_noop, assert_ok, assert_storage_noop};
use sp_core::{H256, U256};
use sp_runtime::DispatchError;
use substrate_fixed::types::I96F32;
use subtensor_runtime_common::{AlphaBalance, NetUid, Token};

// =============================================================================
// Helpers
// =============================================================================

const ROOT_STAKE: u64 = 1_000_000;

/// A validator `hotkey` whose basket holds a dividend from one dynamic subnet, owed in
/// equal parts to `n` root stakers (coldkeys `2000..2000+n`).
fn setup_validator(n: u64) -> (U256, Vec<U256>) {
    let owner_coldkey = U256::from(1001);
    let hotkey = U256::from(1002);
    let netuid = add_dynamic_network(&hotkey, &owner_coldkey);
    remove_owner_registration_stake(netuid);
    fund_pool(netuid);
    SubtensorModule::set_tao_weight(u64::MAX);
    zero_claim_threshold();

    let stakers: Vec<U256> = (0..n)
        .map(|i| U256::from(2000u64.saturating_add(i)))
        .collect();
    for staker in stakers.iter() {
        mock_increase_stake_for_hotkey_and_coldkey_on_subnet(
            &hotkey,
            staker,
            NetUid::ROOT,
            ROOT_STAKE.into(),
        );
    }
    mock_increase_stake_for_hotkey_and_coldkey_on_subnet(
        &hotkey,
        &owner_coldkey,
        netuid,
        10_000_000u64.into(),
    );
    register_on_root(&hotkey, 0);
    SubtensorModule::distribute_emission(
        netuid,
        AlphaBalance::ZERO,
        AlphaBalance::ZERO,
        10_000_000u64.into(),
        AlphaBalance::ZERO,
    );
    flush_baskets();
    for staker in stakers.iter() {
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, staker) > 0);
    }
    (hotkey, stakers)
}

fn config(min: u32, trigger: u64, fallback: u64, max_participants: u32) -> RootClaimBatchConfig {
    RootClaimBatchConfig {
        enabled: true,
        min_participants: min,
        trigger_modulus: trigger,
        fallback_modulus: fallback,
        max_participants_per_batch: max_participants,
        max_batches_per_block: 4,
        max_queue_len: 4_096,
    }
}

fn set_config(config: RootClaimBatchConfig) {
    assert_ok!(SubtensorModule::sudo_set_root_claim_batch_config(
        RuntimeOrigin::root(),
        config
    ));
}

/// Main trigger fires every block; the fallback never does (index `< count` out of 2^64).
fn always_main(min: u32, max_participants: u32) -> RootClaimBatchConfig {
    config(min, 1, u64::MAX, max_participants)
}

/// Fallback picks index 0 every block; the main trigger never fires.
fn only_fallback(min: u32, max_participants: u32) -> RootClaimBatchConfig {
    config(min, u64::MAX, 1, max_participants)
}

/// Store a drand pulse for `round` and make it the newest one.
fn inject_pulse(round: u64) {
    let randomness =
        BoundedVec::truncate_from(sp_io::hashing::blake2_256(&round.to_le_bytes()).to_vec());
    pallet_drand::Pulses::<Test>::insert(
        round,
        pallet_drand::types::Pulse {
            round,
            randomness,
            signature: BoundedVec::default(),
        },
    );
    pallet_drand::LastStoredRound::<Test>::put(round);
}

fn subscribe(coldkey: U256, hotkey: U256, max_shares: Option<u64>) {
    assert_ok!(SubtensorModule::subscribe_root_claim(
        RuntimeOrigin::signed(coldkey),
        hotkey,
        max_shares
    ));
}

fn invariants() {
    SubtensorModule::check_root_claim_batch_invariants().expect("queue invariants hold");
}

fn batch_events() -> Vec<Event<Test>> {
    System::events()
        .into_iter()
        .filter_map(|record| match record.event {
            RuntimeEvent::SubtensorModule(
                event @ (Event::RootClaimBatchExecuted { .. } | Event::RootClaimBatchFailed { .. }),
            ) => Some(event),
            _ => None,
        })
        .collect()
}

// =============================================================================
// Subscription
// =============================================================================

#[test]
fn subscribe_enqueues_and_indexes_validator() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: two stakers who are owed a reward join the waiting line, one uncapped and one capped at 7 shares"
        );
        let (hotkey, stakers) = setup_validator(2);
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, Some(7));

        log::info!("Both requests should be queued in order, the capped one remembering its 7-share limit");
        assert_eq!(
            PendingRootClaims::<Test>::get(hotkey, stakers[0]),
            Some(PendingRootClaimRequest {
                prev: None,
                next: Some(stakers[1]),
                max_shares: None
            })
        );
        assert_eq!(
            PendingRootClaims::<Test>::get(hotkey, stakers[1]),
            Some(PendingRootClaimRequest {
                prev: Some(stakers[0]),
                next: None,
                max_shares: Some(7)
            })
        );
        assert_eq!(
            PendingRootClaimQueueStates::<Test>::get(hotkey),
            RootClaimQueueState {
                head: Some(stakers[0]),
                tail: Some(stakers[1]),
                live: 2
            }
        );
        log::info!("The validator should be marked as having people waiting");
        assert_eq!(PendingRootClaimValidatorCount::<Test>::get(), 1);
        assert_eq!(PendingRootClaimValidators::<Test>::get(0), Some(hotkey));
        log::info!("A subscription notification should be emitted");
        System::assert_has_event(RuntimeEvent::SubtensorModule(Event::RootClaimSubscribed {
            hotkey,
            coldkey: stakers[1],
            max_shares: Some(7),
        }));
        invariants();
    });
}

#[test]
fn subscribe_does_not_move_funds() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a staker owed a reward joins the waiting line");
        let (hotkey, stakers) = setup_validator(1);
        let stake = root_stake_of(&hotkey, &stakers[0]);
        let owed = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]);
        let shares = fund_shares(&hotkey);
        subscribe(stakers[0], hotkey, None);
        log::info!("Joining is only a request, so the staker's stake should stay the same");
        assert_eq!(root_stake_of(&hotkey, &stakers[0]), stake);
        log::info!("What they are owed should stay the same");
        assert_eq!(
            SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]),
            owed
        );
        log::info!("The reward pot should stay the same");
        assert_eq!(fund_shares(&hotkey), shares);
    });
}

#[test]
fn subscribe_twice_fails_without_side_effects() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: a staker already in the waiting line tries to join again with different terms"
        );
        let (hotkey, stakers) = setup_validator(1);
        subscribe(stakers[0], hotkey, None);
        log::info!("The second request should be refused");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(
                RuntimeOrigin::signed(stakers[0]),
                hotkey,
                Some(1)
            ),
            Error::<Test>::RootClaimAlreadySubscribed
        );
        log::info!("The first request should be kept");
        assert_eq!(
            PendingRootClaims::<Test>::get(hotkey, stakers[0]).map(|r| r.max_shares),
            Some(None)
        );
        invariants();
    });
}

#[test]
fn subscribe_requires_owed_shares() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: a stranger with nothing owed, and a validator with no reward pot, try to join the line"
        );
        let (hotkey, _) = setup_validator(1);
        // Unrelated coldkey with no root stake on this validator.
        log::info!("The stranger with nothing owed should be refused");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(
                RuntimeOrigin::signed(U256::from(9999)),
                hotkey,
                None
            ),
            Error::<Test>::RootClaimNothingOwed
        );
        log::info!("The validator with no reward pot should be refused");
        // A hotkey with no basket at all.
        assert_noop!(
            SubtensorModule::subscribe_root_claim(
                RuntimeOrigin::signed(U256::from(9999)),
                U256::from(8888),
                None
            ),
            Error::<Test>::RootClaimNothingOwed
        );
    });
}

#[test]
fn subscribe_rejects_zero_max_shares() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a staker owed a reward asks to be paid at most zero shares");
        let (hotkey, stakers) = setup_validator(1);
        log::info!("The request should be refused as meaningless");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(
                RuntimeOrigin::signed(stakers[0]),
                hotkey,
                Some(0)
            ),
            Error::<Test>::RootClaimNothingOwed
        );
    });
}

#[test]
fn subscribe_rejects_full_queue() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: the waiting line holds one person and is already full, and the next staker tries to join"
        );
        let (hotkey, stakers) = setup_validator(2);
        set_config(RootClaimBatchConfig {
            min_participants: 1,
            max_participants_per_batch: 1,
            max_queue_len: 1,
            ..RootClaimBatchConfig::default()
        });
        subscribe(stakers[0], hotkey, None);
        log::info!("The next staker should be turned away because the line is full");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(RuntimeOrigin::signed(stakers[1]), hotkey, None),
            Error::<Test>::RootClaimQueueFull
        );
        invariants();
    });
}

#[test]
fn subscribe_rejected_during_coldkey_swap() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a staker has announced an account swap and tries to join the line");
        let (hotkey, stakers) = setup_validator(1);
        ColdkeySwapAnnouncements::<Test>::insert(stakers[0], (1u64, H256::zero()));
        log::info!("The staker should be refused while their account is in transition");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(RuntimeOrigin::signed(stakers[0]), hotkey, None),
            Error::<Test>::ColdkeySwapAnnounced
        );
    });
}

#[test]
fn subscribe_rejected_while_disabled_but_unsubscribe_allowed() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: an admin switches batch claiming off while a staker is waiting");
        let (hotkey, stakers) = setup_validator(2);
        subscribe(stakers[0], hotkey, None);
        set_config(RootClaimBatchConfig {
            enabled: false,
            ..always_main(1, 128)
        });
        log::info!("Nobody new should be able to join");
        assert_noop!(
            SubtensorModule::subscribe_root_claim(RuntimeOrigin::signed(stakers[1]), hotkey, None),
            Error::<Test>::RootClaimBatchDisabled
        );
        log::info!("Nothing should be paid, even with fresh randomness");
        // Disabled: the executor does nothing even with a fresh pulse.
        inject_pulse(1);
        assert_storage_noop!({
            SubtensorModule::process_root_claim_batches_block();
        });
        log::info!("The waiting staker should still be able to withdraw");
        assert_ok!(SubtensorModule::unsubscribe_root_claim(
            RuntimeOrigin::signed(stakers[0]),
            hotkey
        ));
        invariants();
    });
}

#[test]
fn unsubscribe_removes_request_and_unindexes() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: the only waiting staker withdraws");
        let (hotkey, stakers) = setup_validator(1);
        subscribe(stakers[0], hotkey, None);
        assert_ok!(SubtensorModule::unsubscribe_root_claim(
            RuntimeOrigin::signed(stakers[0]),
            hotkey
        ));
        log::info!("The staker's request and place in line should be removed");
        assert!(!PendingRootClaims::<Test>::contains_key(hotkey, stakers[0]));
        assert!(!PendingRootClaimQueueStates::<Test>::contains_key(hotkey));
        log::info!("The validator's waiting entry should be removed");
        assert_eq!(PendingRootClaimValidatorCount::<Test>::get(), 0);
        assert!(!PendingRootClaimValidatorIndex::<Test>::contains_key(
            hotkey
        ));
        log::info!("A withdrawal notification should be emitted");
        System::assert_has_event(RuntimeEvent::SubtensorModule(
            Event::RootClaimUnsubscribed {
                hotkey,
                coldkey: stakers[0],
            },
        ));
        invariants();
    });
}

#[test]
fn unsubscribe_without_request_fails() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a staker who never joined tries to withdraw");
        let (hotkey, stakers) = setup_validator(1);
        log::info!("The withdrawal should be refused");
        assert_noop!(
            SubtensorModule::unsubscribe_root_claim(RuntimeOrigin::signed(stakers[0]), hotkey),
            Error::<Test>::RootClaimNotSubscribed
        );
    });
}

#[test]
fn validator_index_stays_dense_on_swap_remove() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: three validators have people waiting and the first one's line is emptied"
        );
        let (hotkey, stakers) = setup_validator(1);
        // Two more validators, indexed directly through the queue primitives.
        let (a, b) = (U256::from(7001), U256::from(7002));
        assert_ok!(SubtensorModule::enqueue_pending_root_claim(
            &a,
            &stakers[0],
            None,
            10
        ));
        subscribe(stakers[0], hotkey, None);
        assert_ok!(SubtensorModule::enqueue_pending_root_claim(
            &b,
            &stakers[0],
            None,
            10
        ));
        log::info!("The three validators should be listed");
        assert_eq!(PendingRootClaimValidatorCount::<Test>::get(), 3);
        log::info!(
            "The list of validators should stay compact with no gaps after the first is removed"
        );
        // Removing the first moves the last into its slot.
        SubtensorModule::remove_pending_root_claim(&a, &stakers[0]);
        assert_eq!(PendingRootClaimValidatorCount::<Test>::get(), 2);
        assert_eq!(PendingRootClaimValidators::<Test>::get(0), Some(b));
        assert_eq!(PendingRootClaimValidators::<Test>::get(1), Some(hotkey));
        invariants();
    });
}

// =============================================================================
// Configuration
// =============================================================================

#[test]
fn config_requires_root() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: an ordinary account tries to change the batch settings");
        log::info!("The change should be refused because only the chain administrator may make it");
        assert_noop!(
            SubtensorModule::sudo_set_root_claim_batch_config(
                RuntimeOrigin::signed(U256::from(1)),
                always_main(1, 1)
            ),
            DispatchError::BadOrigin
        );
    });
}

#[test]
fn config_rejects_invalid_values() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: the administrator submits ten nonsensical settings, then a sensible one"
        );
        let base = RootClaimBatchConfig::default();
        assert!(base.is_valid());
        let invalid = [
            RootClaimBatchConfig {
                trigger_modulus: 0,
                ..base
            },
            RootClaimBatchConfig {
                fallback_modulus: 0,
                ..base
            },
            RootClaimBatchConfig {
                min_participants: 0,
                ..base
            },
            RootClaimBatchConfig {
                max_participants_per_batch: 0,
                min_participants: 0,
                ..base
            },
            RootClaimBatchConfig {
                max_participants_per_batch: RootClaimBatchConfig::MAX_PARTICIPANTS_PER_BATCH + 1,
                ..base
            },
            RootClaimBatchConfig {
                min_participants: base.max_participants_per_batch + 1,
                ..base
            },
            RootClaimBatchConfig {
                max_batches_per_block: 0,
                ..base
            },
            RootClaimBatchConfig {
                max_batches_per_block: RootClaimBatchConfig::MAX_BATCHES_PER_BLOCK + 1,
                ..base
            },
            RootClaimBatchConfig {
                max_queue_len: base.max_participants_per_batch - 1,
                ..base
            },
            RootClaimBatchConfig {
                max_queue_len: RootClaimBatchConfig::MAX_QUEUE_LEN + 1,
                ..base
            },
        ];
        log::info!("All ten nonsensical settings should be refused");
        for config in invalid {
            assert_noop!(
                SubtensorModule::sudo_set_root_claim_batch_config(RuntimeOrigin::root(), config),
                Error::<Test>::InvalidRootClaimBatchConfig
            );
        }
        log::info!("The current settings should stay unchanged");
        assert_eq!(RootClaimBatchConfiguration::<Test>::get(), base);
        log::info!("A sensible setting should be accepted and announced");
        set_config(always_main(1, 1));
        System::assert_has_event(RuntimeEvent::SubtensorModule(
            Event::RootClaimBatchConfigSet {
                config: always_main(1, 1),
            },
        ));
    });
}

#[test]
fn subscribe_weight_is_at_least_two_percent_of_a_claim() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: the cost of joining the line is compared with the cost of a direct claim"
        );
        let claim = SubtensorModule::root_claim_hotkey_declared_weight();
        let weight = SubtensorModule::subscribe_root_claim_weight();
        log::info!("Joining should cost at least 2% of a direct claim");
        assert!(weight.ref_time() >= claim.ref_time() / 50);
        assert!(weight.proof_size() >= claim.proof_size() / 50);
        log::info!("Joining should cost less than a full claim");
        assert!(weight.all_lt(claim));
    });
}

// =============================================================================
// Execution
// =============================================================================

#[test]
fn main_trigger_executes_batch_and_pays_everyone() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: Three equally staked stakers join a group that needs at least three members"
        );
        let (hotkey, stakers) = setup_validator(3);
        set_config(always_main(3, 128));
        let before: Vec<u64> = stakers.iter().map(|s| root_stake_of(&hotkey, s)).collect();
        let owed: Vec<u64> = stakers
            .iter()
            .map(|s| SubtensorModule::get_basket_owed_shares(&hotkey, s))
            .collect();
        let shares_before = BasketShares::<Test>::get(hotkey);
        for staker in stakers.iter() {
            subscribe(*staker, hotkey, None);
        }

        inject_pulse(1);
        let weight = SubtensorModule::process_root_claim_batches_block();
        assert!(weight.all_lte(SubtensorModule::root_claim_batch_block_budget()));

        let gains: Vec<u64> = stakers
            .iter()
            .zip(before.iter())
            .map(|(s, b)| root_stake_of(&hotkey, s) - b)
            .collect();
        log::info!("Each staker should be paid");
        for gain in gains.iter() {
            assert!(*gain > 0);
        }
        log::info!("Each staker should be paid the same amount");
        // Equal owed shares => equal payout, to the rao (pro-rata split of one sale).
        assert!(gains.iter().max().unwrap() - gains.iter().min().unwrap() <= 1);
        log::info!("The payout should use up exactly the rewards owed");
        // Exactly the owed shares were burned and every watermark advanced by its owed.
        assert_eq!(
            BasketShares::<Test>::get(hotkey),
            shares_before - owed.iter().sum::<u64>()
        );
        for staker in stakers.iter() {
            assert!(SubtensorModule::get_basket_owed_shares(&hotkey, staker) <= 1);
        }
        log::info!("The line should be cleared");
        // Queue consumed and validator unindexed.
        assert_eq!(PendingRootClaimValidatorCount::<Test>::get(), 0);
        assert!(
            PendingRootClaims::<Test>::iter_prefix(hotkey)
                .next()
                .is_none()
        );
        log::info!("One summary notification should be emitted for the whole batch");
        assert_eq!(
            batch_events(),
            vec![Event::RootClaimBatchExecuted {
                hotkey,
                consumed: 3,
                redeemed: 3,
                tao: gains.iter().sum::<u64>().into(),
                fallback: false,
            }]
        );
        invariants();
    });
}

#[test]
fn batch_sells_each_row_once_regardless_of_participants() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: five stakers are paid in one batch"
        );
        let (hotkey, stakers) = setup_validator(5);
        let rows = SubtensorModule::get_basket_holdings(&hotkey).len() as u32;
        for staker in stakers.iter() {
            subscribe(*staker, hotkey, None);
        }
        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        log::info!("All five stakers should be served in the batch");
        assert!(work.ran);
        assert_eq!(work.consumed, 5);
        log::info!("The reward pot should be converted to TAO once for the whole group, so cost does not grow with the number of people");
        // One redemption per fund row for all five participants, not five per row.
        assert!(work.outcome.realized <= rows);
        assert!(work.outcome.realized > 0);
    });
}

#[test]
fn batch_payout_matches_sequential_direct_claims() {
    log::info!("Scenario: four stakers are paid once by a batch and once by claiming individually");
    let run = |batched: bool| -> Vec<u64> {
        let mut gains = Vec::new();
        new_test_ext(1).execute_with(|| {
            let (hotkey, stakers) = setup_validator(4);
            let before: Vec<u64> = stakers.iter().map(|s| root_stake_of(&hotkey, s)).collect();
            if batched {
                for staker in stakers.iter() {
                    subscribe(*staker, hotkey, None);
                }
                SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
            } else {
                for staker in stakers.iter() {
                    assert_ok!(SubtensorModule::claim_root_with_hotkey(
                        RuntimeOrigin::signed(*staker),
                        hotkey
                    ));
                }
            }
            gains = stakers
                .iter()
                .zip(before)
                .map(|(s, b)| root_stake_of(&hotkey, s) - b)
                .collect();
        });
        gains
    };
    let batched = run(true);
    let direct = run(false);
    let batched_total: u64 = batched.iter().sum();
    let direct_total: u64 = direct.iter().sum();
    log::info!("The batch and the direct claims should both pay out");
    assert!(batched_total > 0);
    log::info!("Totals and each person's payout should match within a tiny margin");
    // Both pay the NAV-priced entitlement; they differ only by sequential-sale slippage.
    let tolerance = direct_total / 1_000 + 4;
    assert!(batched_total.abs_diff(direct_total) <= tolerance);
    for (b, d) in batched.iter().zip(direct.iter()) {
        assert!(b.abs_diff(*d) <= direct_total / 1_000 + 1);
    }
}

#[test]
fn main_trigger_waits_for_min_participants() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: only two of the required three stakers are waiting, then a third joins and new randomness arrives"
        );
        let (hotkey, stakers) = setup_validator(3);
        set_config(always_main(3, 128));
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, None);
        let owed = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]);

        inject_pulse(1);
        SubtensorModule::process_root_claim_batches_block();
        log::info!("Nothing should be paid while fewer than the required stakers are waiting");
        assert!(batch_events().is_empty());
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(hotkey).live, 2);
        assert_eq!(
            SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]),
            owed
        );

        subscribe(stakers[2], hotkey, None);
        inject_pulse(2);
        SubtensorModule::process_root_claim_batches_block();
        log::info!("The batch should run once the third staker joins and new randomness arrives");
        assert_eq!(batch_events().len(), 1);
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]) <= 1);
        invariants();
    });
}

#[test]
fn fallback_executes_below_min_participants() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a minimum group of 100 is required but one staker waits");
        let (hotkey, stakers) = setup_validator(1);
        set_config(only_fallback(100, 128));
        subscribe(stakers[0], hotkey, None);
        let before = root_stake_of(&hotkey, &stakers[0]);

        inject_pulse(1);
        SubtensorModule::process_root_claim_batches_block();
        log::info!(
            "The backup trigger should still pay the lone staker, so a small line is never stuck"
        );
        assert!(root_stake_of(&hotkey, &stakers[0]) > before);
        assert!(matches!(
            batch_events().as_slice(),
            [Event::RootClaimBatchExecuted {
                fallback: true,
                consumed: 1,
                redeemed: 1,
                ..
            }]
        ));
        invariants();
    });
}

#[test]
fn no_execution_without_fresh_drand_pulse() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: a staker waits with no randomness published, then one round is published"
        );
        let (hotkey, stakers) = setup_validator(1);
        set_config(always_main(1, 128));
        subscribe(stakers[0], hotkey, None);

        // No pulse stored at all.
        SubtensorModule::process_root_claim_batches_block();
        log::info!("Nothing should run without randomness");
        assert!(batch_events().is_empty());

        log::info!(
            "Once one round is published the batch should run exactly once and pay the staker"
        );
        // A pulse is used once; a stalled beacon does not re-roll it.
        inject_pulse(5);
        SubtensorModule::process_root_claim_batches_block();
        assert_eq!(LastRootClaimBatchDrandRound::<Test>::get(), 5);
        assert_eq!(batch_events().len(), 1);
        assert!(!PendingRootClaims::<Test>::contains_key(hotkey, stakers[0]));
        invariants();
    });
}

#[test]
fn stalled_beacon_does_not_retrigger() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: the randomness source gets stuck on one round while two stakers wait, then a newer round arrives"
        );
        let (hotkey, stakers) = setup_validator(2);
        set_config(always_main(1, 1));
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, None);

        inject_pulse(5);
        SubtensorModule::process_root_claim_batches_block();
        log::info!("The stuck round should trigger only one batch");
        assert_eq!(batch_events().len(), 1);
        log::info!("The other staker should stay queued while the round is unchanged");
        // Same round again: nothing more runs, the second request stays queued.
        SubtensorModule::process_root_claim_batches_block();
        assert_eq!(batch_events().len(), 1);
        assert!(PendingRootClaims::<Test>::contains_key(hotkey, stakers[1]));
        log::info!("The other staker should be paid when a newer round arrives");
        // A newer round drains it.
        inject_pulse(6);
        SubtensorModule::process_root_claim_batches_block();
        assert_eq!(batch_events().len(), 2);
        invariants();
    });
}

#[test]
fn batch_consumes_fifo_up_to_cap() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: three stakers wait but a batch may serve two");
        let (hotkey, stakers) = setup_validator(3);
        for staker in stakers.iter() {
            subscribe(*staker, hotkey, None);
        }
        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 2, false);
        log::info!("The first two in line should be paid");
        assert_eq!(work.consumed, 2);
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]) <= 1);
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[1]) <= 1);
        log::info!("The third staker should keep waiting");
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[2]) > 0);
        assert_eq!(
            PendingRootClaimQueueStates::<Test>::get(hotkey),
            RootClaimQueueState {
                head: Some(stakers[2]),
                tail: Some(stakers[2]),
                live: 1
            }
        );
        invariants();
    });
}

#[test]
fn dequeue_skips_cancelled_holes() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: three stakers join and the middle one withdraws, then the line is served"
        );
        let (hotkey, stakers) = setup_validator(3);
        for staker in stakers.iter() {
            subscribe(*staker, hotkey, None);
        }
        // Cancel the middle request: intrusive unlink leaves zero holes.
        assert_ok!(SubtensorModule::unsubscribe_root_claim(
            RuntimeOrigin::signed(stakers[1]),
            hotkey
        ));
        invariants();
        let popped = SubtensorModule::dequeue_pending_root_claims(&hotkey, 2);
        log::info!("The withdrawn person should be unlinked and the other two taken in order");
        assert_eq!(
            popped.iter().map(|(c, _)| *c).collect::<Vec<_>>(),
            vec![stakers[0], stakers[2]]
        );
        assert!(!PendingRootClaimQueueStates::<Test>::contains_key(hotkey));
        invariants();
    });
}

#[test]
fn partial_claim_redeems_only_max_shares() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: a staker asks to be paid for only half of what they are owed");
        let (hotkey, stakers) = setup_validator(1);
        let owed = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]);
        let cap = owed / 2;
        let claimed_before = BasketClaimed::<Test>::get(hotkey, stakers[0]);
        let shares_before = BasketShares::<Test>::get(hotkey);
        subscribe(stakers[0], hotkey, Some(cap));

        SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);

        log::info!("Only the requested half should be paid");
        assert_eq!(BasketShares::<Test>::get(hotkey), shares_before - cap);
        // The watermark advanced by the cap plus the stake rebase of the paid TAO; the
        // remaining entitlement is what was not redeemed.
        assert!(BasketClaimed::<Test>::get(hotkey, stakers[0]) >= claimed_before + i128::from(cap));
        // Within the one-share rounding residue a direct claim also leaves.
        log::info!("The rest should stay owed");
        assert!(
            SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]).abs_diff(owed - cap) <= 1
        );
    });
}

#[test]
fn participant_with_coldkey_swap_is_skipped_and_keeps_entitlement() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: two stakers wait and one announces an account swap after joining");
        let (hotkey, stakers) = setup_validator(2);
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, None);
        let owed = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[1]);
        let stake = root_stake_of(&hotkey, &stakers[1]);
        // Announced after subscribing: the dispatch guard cannot see on_initialize work.
        ColdkeySwapAnnouncements::<Test>::insert(stakers[1], (1u64, H256::zero()));

        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        log::info!("The other staker should be paid");
        assert_eq!(work.consumed, 2);
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]) <= 1);
        log::info!("The swapping staker should be skipped but keep their full entitlement");
        assert_eq!(
            SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[1]),
            owed
        );
        assert_eq!(root_stake_of(&hotkey, &stakers[1]), stake);
        invariants();
    });
}

#[test]
fn participant_below_threshold_keeps_entitlement() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: two stakers wait, one with a large claim and one tiny, and the minimum payout is set above the tiny one"
        );
        let (hotkey, stakers) = setup_validator(2);
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, Some(1));
        let owed_small = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[1]);
        // A one-share request is worth well under one TAO; the big one is not.
        let big = SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]);
        assert!(big > 1_000);
        RootClaimableThreshold::<Test>::insert(NetUid::ROOT, I96F32::from_num(100));

        SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        log::info!("The large claim should be paid");
        assert!(SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[0]) <= 1);
        log::info!("The tiny claim should stay owed");
        assert_eq!(
            SubtensorModule::get_basket_owed_shares(&hotkey, &stakers[1]),
            owed_small
        );
    });
}

#[test]
fn batch_skipped_when_weight_budget_is_short_and_queue_kept() {
    new_test_ext(1).execute_with(|| {
        log::info!("Scenario: the block has no spare computing budget and a staker is waiting");
        let (hotkey, stakers) = setup_validator(1);
        subscribe(stakers[0], hotkey, None);
        let (ran, used) =
            SubtensorModule::try_execute_root_claim_batch(&hotkey, false, 128, Weight::zero());
        log::info!("The batch should not run");
        assert!(!ran);
        // The admission reads are still charged.
        assert!(used.ref_time() > 0);
        log::info!("The waiting staker should keep their place");
        assert!(PendingRootClaims::<Test>::contains_key(hotkey, stakers[0]));
        invariants();
    });
}

#[test]
fn stale_request_after_unstake_is_consumed_as_noop() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: a staker joins the line and then claims directly before the batch runs"
        );
        let (hotkey, stakers) = setup_validator(1);
        subscribe(stakers[0], hotkey, None);
        // The entitlement is redeemed directly before the batch runs.
        assert_ok!(SubtensorModule::claim_root_with_hotkey(
            RuntimeOrigin::signed(stakers[0]),
            hotkey
        ));
        let stake = root_stake_of(&hotkey, &stakers[0]);
        let shares = BasketShares::<Test>::get(hotkey);

        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        log::info!("The batch should find nothing left to pay");
        assert_eq!(work.consumed, 1);
        // At most the one-share rounding residue of the direct claim is redeemed.
        log::info!("The staker should not be paid twice");
        assert!(BasketShares::<Test>::get(hotkey).abs_diff(shares) <= 1);
        assert!(root_stake_of(&hotkey, &stakers[0]).abs_diff(stake) <= 1);
        log::info!("The request should be removed");
        assert!(!PendingRootClaims::<Test>::contains_key(hotkey, stakers[0]));
        invariants();
    });
}

#[test]
fn on_initialize_runs_the_executor() {
    new_test_ext(1).execute_with(|| {
        log::info!(
            "Scenario: a staker waits and randomness is available, then the chain moves to the next block"
        );
        let (hotkey, stakers) = setup_validator(1);
        set_config(always_main(1, 128));
        subscribe(stakers[0], hotkey, None);
        let before = root_stake_of(&hotkey, &stakers[0]);
        inject_pulse(1);
        run_to_block(System::block_number() + 1);
        log::info!("The batch should be triggered automatically and pay the staker");
        assert!(root_stake_of(&hotkey, &stakers[0]) > before);
        assert!(!PendingRootClaims::<Test>::contains_key(hotkey, stakers[0]));
    });
}

#[test]
fn mainnet_scale_128_rows_and_128_participants_fit_block_budget() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(128);
        let escrow = SubtensorModule::get_beta_escrow_account_id();
        for i in 1..=127u16 {
            let netuid = NetUid::from(100 + i);
            mock_increase_stake_for_hotkey_and_coldkey_on_subnet(
                &hotkey,
                &escrow,
                netuid,
                1_000_000u64.into(),
            );
        }
        assert_eq!(SubtensorModule::get_basket_holdings(&hotkey).len(), 128);
        for s in stakers.iter() {
            subscribe(*s, hotkey, None);
        }
        let budget = SubtensorModule::root_claim_batch_block_budget();
        let (ran, used) =
            SubtensorModule::try_execute_root_claim_batch(&hotkey, false, 128, budget);
        assert!(ran, "128-row fund with 128 participants must execute");
        assert!(used.all_lte(budget), "used weight must stay within budget");
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(hotkey).live, 0);
        invariants();
    });
}

#[test]
fn hole_stuffing_cannot_starve_queue_or_exceed_budget() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(12);
        set_config(always_main(1, 128));
        subscribe(stakers[0], hotkey, None);
        for _ in 0..300 {
            subscribe(stakers[1], hotkey, None);
            assert_ok!(SubtensorModule::unsubscribe_root_claim(
                RuntimeOrigin::signed(stakers[1]),
                hotkey
            ));
        }
        for s in &stakers[2..12] {
            subscribe(*s, hotkey, None);
        }
        assert_ok!(SubtensorModule::unsubscribe_root_claim(
            RuntimeOrigin::signed(stakers[0]),
            hotkey
        ));
        inject_pulse(1);
        let budget = SubtensorModule::root_claim_batch_block_budget();
        let used = SubtensorModule::process_root_claim_batches_block();
        assert!(used.all_lte(budget));
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(hotkey).live, 0);
        assert!(matches!(
            batch_events().as_slice(),
            [Event::RootClaimBatchExecuted {
                consumed: 10,
                redeemed: 10,
                ..
            }]
        ));
        invariants();
    });
}

#[test]
fn rounding_residue_above_basket_shares_does_not_fail_batch() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(3);
        for s in stakers.iter() {
            for _ in 0..5 {
                let add = 1u64;
                mock_increase_stake_for_hotkey_and_coldkey_on_subnet(
                    &hotkey,
                    s,
                    NetUid::ROOT,
                    add.into(),
                );
                assert_ok!(
                    SubtensorModule::add_stake_adjust_root_claimed_for_hotkey_and_coldkey(
                        &hotkey, s, add
                    )
                );
            }
        }
        let shares_total = BasketShares::<Test>::get(hotkey);
        let owed_sum: u64 = stakers
            .iter()
            .map(|s| SubtensorModule::get_basket_owed_shares(&hotkey, s))
            .sum();
        assert!(owed_sum > shares_total);
        for s in stakers.iter() {
            subscribe(*s, hotkey, None);
        }
        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        assert!(work.ran);
        assert!(work.outcome.tao > 0);
        assert!(!matches!(
            batch_events().as_slice(),
            [Event::RootClaimBatchFailed { .. }]
        ));
        invariants();
    });
}

#[test]
fn event_redeemed_counts_only_actually_redeemed_claimants() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(3);
        RootClaimableThreshold::<Test>::insert(NetUid::ROOT, I96F32::from_num(500_000));
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, Some(1));
        subscribe(stakers[2], hotkey, Some(1));
        let _ = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        assert!(matches!(
            batch_events().as_slice(),
            [Event::RootClaimBatchExecuted {
                consumed: 3,
                redeemed: 1,
                ..
            }]
        ));
        invariants();
    });
}

#[test]
fn final_batch_leaves_zero_stranded_dust_behind_zero_shares() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(3);
        let owed_sum: u64 = stakers
            .iter()
            .map(|s| SubtensorModule::get_basket_owed_shares(&hotkey, s))
            .sum();
        BasketShares::<Test>::insert(hotkey, owed_sum);
        for s in stakers.iter() {
            subscribe(*s, hotkey, None);
        }
        let work = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        assert!(work.outcome.tao > 0);
        assert_eq!(BasketShares::<Test>::get(hotkey), 0);
        assert!(SubtensorModule::get_basket_holdings(&hotkey).is_empty());
        invariants();
    });
}

#[test]
fn zero_payout_participant_keeps_shares_unburned() {
    new_test_ext(1).execute_with(|| {
        let (hotkey, stakers) = setup_validator(2);
        let escrow = SubtensorModule::get_beta_escrow_account_id();
        mock_increase_stake_for_hotkey_and_coldkey_on_subnet(
            &hotkey,
            &escrow,
            NetUid::ROOT,
            5_000_000u64.into(),
        );
        BasketShares::<Test>::insert(hotkey, 20_000_000u64);
        let stake1_before = root_stake_of(&hotkey, &stakers[1]);
        let claimed1_before = BasketClaimed::<Test>::get(hotkey, stakers[1]);
        subscribe(stakers[0], hotkey, None);
        subscribe(stakers[1], hotkey, Some(2));
        let _ = SubtensorModule::execute_root_claim_batch(&hotkey, 128, false);
        assert_eq!(root_stake_of(&hotkey, &stakers[1]), stake1_before);
        assert_eq!(
            BasketClaimed::<Test>::get(hotkey, stakers[1]),
            claimed1_before
        );
        invariants();
    });
}

#[test]
fn hotkey_swap_migrates_pending_root_claims_and_coldkey_swap_clears_old() {
    new_test_ext(1).execute_with(|| {
        let (old_hotkey, stakers) = setup_validator(2);
        let new_hotkey = U256::from(5555);
        subscribe(stakers[0], old_hotkey, None);
        subscribe(stakers[1], old_hotkey, None);

        SubtensorModule::transfer_basket_for_new_hotkey(&old_hotkey, &new_hotkey);
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(old_hotkey).live, 0);
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(new_hotkey).live, 2);
        invariants();

        // Simulate coldkey swap cleanup for stakers[0]
        crate::StakingHotkeys::<Test>::insert(stakers[0], vec![new_hotkey]);
        SubtensorModule::remove_coldkey_pending_root_claims(&stakers[0]);
        assert!(!PendingRootClaims::<Test>::contains_key(
            new_hotkey, stakers[0]
        ));
        assert_eq!(PendingRootClaimQueueStates::<Test>::get(new_hotkey).live, 1);
        invariants();
    });
}
