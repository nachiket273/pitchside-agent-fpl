from schemas.player_state import (
    InjuryStatus,
    MyTeamConfig,
    OwnedPlayer,
    PlayerState,
    Position,
    QuantSignals,
)
from src.optimizer.transfer_solver import TransferAndChipOptimizer


def _build_transfer_pool() -> list[PlayerState]:
    """Creates 30 players across 10 clubs: 15 baseline owned + 15 stronger upgrades."""
    # Exact 15-man squad layout: 2 GKP, 5 DEF, 5 MID, 3 FWD
    positions = [
        Position.GKP,
        Position.GKP,
        Position.DEF,
        Position.DEF,
        Position.DEF,
        Position.DEF,
        Position.DEF,
        Position.MID,
        Position.MID,
        Position.MID,
        Position.MID,
        Position.MID,
        Position.FWD,
        Position.FWD,
        Position.FWD,
    ]
    players: list[PlayerState] = []

    # IDs 1..15: Current owned squad (solid baseline ~5.0 xP, moderate ownership)
    for idx, pos in enumerate(positions, start=1):
        club_id = ((idx - 1) % 10) + 1
        players.append(
            PlayerState(
                player_id=idx,
                web_name=f"Owned_{idx}",
                full_name=f"Owned Player {idx}",
                team_id=club_id,
                team_short=f"C{club_id:02d}",
                position=pos,
                now_cost=5.5,
                status=InjuryStatus.AVAILABLE,
                chance_of_playing=100,
                quant=QuantSignals(
                    fpl_ep_next=5.0,
                    top_10k_eo=0.25 if idx <= 11 else 0.05,
                    baseline_xp_mean=5.0,
                    baseline_xp_horizon=25.0,
                    baseline_xp_sigma=1.8,
                ),
            )
        )

    # IDs 16..30: Market targets (varied ownership and higher ceilings/horizons)
    for offset, pos in enumerate(positions, start=1):
        pid = 15 + offset
        club_id = ((offset + 2) % 10) + 1
        players.append(
            PlayerState(
                player_id=pid,
                web_name=f"Target_{pid}",
                full_name=f"Target Player {pid}",
                team_id=club_id,
                team_short=f"C{club_id:02d}",
                position=pos,
                now_cost=6.0,
                status=InjuryStatus.AVAILABLE,
                chance_of_playing=100,
                quant=QuantSignals(
                    fpl_ep_next=6.2,
                    top_10k_eo=0.60 if offset % 2 == 0 else 0.06,
                    baseline_xp_mean=6.2,
                    baseline_xp_horizon=31.0,
                    baseline_xp_sigma=2.9,
                ),
            )
        )

    return players


def _default_owned_squad() -> list[OwnedPlayer]:
    return [OwnedPlayer(player_id=i, selling_price=5.5) for i in range(1, 16)]


def test_free_transfer_replaces_injured_starter_within_budget():
    pool = _build_transfer_pool()
    # Injure Owned_8 (MID) so replacing him yields a clear +6.2 xP gain
    pool[7].status = InjuryStatus.INJURED
    pool[7].chance_of_playing = 0
    pool[7].quant.baseline_xp_mean = 0.0
    pool[7].quant.baseline_xp_horizon = 0.0

    team_cfg = MyTeamConfig(
        manager_id=123456,
        gameweek=16,
        squad=_default_owned_squad(),
        bank=2.0,  # £84.5m total budget covers £83.0m upgrade + £1.0m horizon bank reserve
        free_transfers=1,
        max_hits_allowed=1,
        chips_available={
            "wildcard": False,
            "free_hit": False,
            "triple_captain": False,
            "bench_boost": False,
        },
    )

    optimizer = TransferAndChipOptimizer()
    briefing = optimizer.evaluate_manager_options(pool, team_cfg)

    assert briefing.free_transfer_plan.transfers_used == 1
    assert briefing.free_transfer_plan.hits_taken == 0
    assert briefing.free_transfer_plan.moves[0].out_player_id == 8
    assert briefing.free_transfer_plan.net_xp_next_1 > briefing.hold_plan.net_xp_next_1
    assert briefing.recommended_chip == "none"


def test_takes_minus_4_hit_only_when_net_xp_beats_penalty():
    pool = _build_transfer_pool()
    # Two starters (Owned_8 MID and Owned_13 FWD) are ruled out (0 xP)
    for idx in (7, 12):
        pool[idx].status = InjuryStatus.INJURED
        pool[idx].chance_of_playing = 0
        pool[idx].quant.baseline_xp_mean = 0.0
        pool[idx].quant.baseline_xp_horizon = 0.0

    # Boost two matching targets (Target_23 MID and Target_28 FWD) to 10.5 xP (+5.5 over 5.0 baseline)
    # so the second transfer clears both the -4 hit penalty and the 0.88 bench-weight discount
    for idx in (22, 27):
        pool[idx].quant.baseline_xp_mean = 10.5
        pool[idx].quant.baseline_xp_horizon = 48.0

    team_cfg = MyTeamConfig(
        manager_id=123456,
        gameweek=16,
        squad=_default_owned_squad(),
        bank=2.0,
        free_transfers=1,
        max_hits_allowed=2,
        chips_available={
            "wildcard": False,
            "free_hit": False,
            "triple_captain": False,
            "bench_boost": False,
        },
    )

    optimizer = TransferAndChipOptimizer()
    briefing = optimizer.evaluate_manager_options(pool, team_cfg)

    assert briefing.hit_transfer_plan is not None
    assert briefing.hit_transfer_plan.transfers_used == 2
    assert briefing.hit_transfer_plan.hits_taken == 1
    assert briefing.hit_transfer_plan.point_hit_cost == 4
    assert (
        briefing.hit_transfer_plan.net_xp_next_1
        > briefing.free_transfer_plan.net_xp_next_1
    )


def test_wildcard_trigger_generates_three_draft_portfolios():
    pool = _build_transfer_pool()
    # Simulate a squad crisis: 8 owned players blanking / injured
    for idx in range(8):
        pool[idx].quant.baseline_xp_mean = 0.5
        pool[idx].quant.baseline_xp_horizon = 2.5

    team_cfg = MyTeamConfig(
        manager_id=123456,
        gameweek=16,
        squad=_default_owned_squad(),
        bank=8.0,  # Total budget £90.5m comfortably affords all 15 £6.0m targets (£90.0m)
        free_transfers=1,
        max_hits_allowed=1,
        chips_available={
            "wildcard": True,
            "free_hit": False,
            "triple_captain": False,
            "bench_boost": False,
        },
        chip_thresholds={
            "triple_captain_min_gain": 9.0,
            "bench_boost_min_gain": 12.0,
            "free_hit_min_gain": 14.0,
            "wildcard_min_5gw_gain": 15.0,
        },
    )

    optimizer = TransferAndChipOptimizer()
    briefing = optimizer.evaluate_manager_options(pool, team_cfg)

    assert briefing.recommended_chip == "wildcard"
    assert briefing.chip_three_drafts is not None
    assert set(briefing.chip_three_drafts.keys()) == {
        "shield_floor",
        "spear_ceiling",
        "horizon_value",
    }
