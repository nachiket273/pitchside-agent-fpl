from collections import Counter

from schemas.player_state import InjuryStatus, PlayerState, Position, QuantSignals
from src.optimizer.milp_solver import MILPSquadOptimizer


def _build_synthetic_pool() -> list[PlayerState]:
    """Creates 40 players across 10 clubs with varied prices, EO, ceiling, and 5-GW horizon."""
    players: list[PlayerState] = []
    pid = 1

    # Position distribution per 10-player tier: 1 GKP, 3 DEF, 4 MID, 2 FWD (x4 tiers = 40 players)
    tier_positions = [
        Position.GKP,
        Position.DEF,
        Position.DEF,
        Position.DEF,
        Position.MID,
        Position.MID,
        Position.MID,
        Position.MID,
        Position.FWD,
        Position.FWD,
    ]

    for tier in range(4):
        for idx, pos in enumerate(tier_positions):
            club_id = (pid % 10) + 1
            is_template = tier == 0
            is_differential = tier == 1

            cost = (
                4.5 + (3 - tier) * 1.8
                if pos != Position.GKP
                else 4.2 + (3 - tier) * 0.4
            )
            eo = (
                0.85
                if is_template
                else (0.06 if is_differential else (0.22 if tier == 2 else 0.02))
            )
            base_mean = 5.8 if is_template else (5.5 if is_differential else 3.2)
            sigma = 1.6 if is_template else (3.4 if is_differential else 1.5)
            horizon = 26.0 if is_template else (33.0 if tier == 2 else 16.0)

            players.append(
                PlayerState(
                    player_id=pid,
                    web_name=f"P{pid}_{pos.value}",
                    full_name=f"Player {pid}",
                    team_id=club_id,
                    team_short=f"CL{club_id}",
                    position=pos,
                    now_cost=round(cost, 1),
                    status=InjuryStatus.AVAILABLE,
                    chance_of_playing=100,
                    quant=QuantSignals(
                        fpl_ep_next=base_mean,
                        top_10k_eo=eo,
                        baseline_xp_mean=base_mean,
                        baseline_xp_horizon=horizon,
                        baseline_xp_sigma=sigma,
                    ),
                )
            )
            pid += 1

    return players


def test_solver_generates_three_valid_distinct_drafts():
    pool = _build_synthetic_pool()
    player_map = {p.player_id: p for p in pool}
    optimizer = MILPSquadOptimizer()

    drafts = optimizer.solve_all_profiles(pool, gameweek=16)
    assert set(drafts.keys()) == {"shield_floor", "spear_ceiling", "horizon_value"}

    for squad in drafts.values():
        all_ids = squad.starting_xi_ids + squad.bench_ids
        assert len(all_ids) == 15
        assert len(set(all_ids)) == 15

        # Squad position quotas: 2 GKP, 5 DEF, 5 MID, 3 FWD
        squad_positions = Counter(player_map[pid].position for pid in all_ids)
        assert squad_positions == {
            Position.GKP: 2,
            Position.DEF: 5,
            Position.MID: 5,
            Position.FWD: 3,
        }

        # Valid Starting XI formation
        xi_positions = Counter(
            player_map[pid].position for pid in squad.starting_xi_ids
        )
        assert xi_positions[Position.GKP] == 1
        assert 3 <= xi_positions[Position.DEF] <= 5
        assert 2 <= xi_positions[Position.MID] <= 5
        assert 1 <= xi_positions[Position.FWD] <= 3

        # Max 3 players per club
        club_counts = Counter(player_map[pid].team_id for pid in all_ids)
        assert max(club_counts.values()) <= 3

        # Captain & Vice-Captain distinct and in Starting XI
        assert squad.captain_id in squad.starting_xi_ids
        assert squad.vice_captain_id in squad.starting_xi_ids
        assert squad.captain_id != squad.vice_captain_id

    # Profile-specific assertions
    shield = drafts["shield_floor"]
    spear = drafts["spear_ceiling"]
    horizon = drafts["horizon_value"]

    assert shield.total_cost <= 100.0
    assert horizon.total_cost <= 99.0  # Respects min_bank_reserve: 1.0

    shield_diffs = sum(
        1 for pid in shield.starting_xi_ids if player_map[pid].quant.top_10k_eo < 0.10
    )
    spear_diffs = sum(
        1 for pid in spear.starting_xi_ids if player_map[pid].quant.top_10k_eo < 0.15
    )
    assert shield_diffs <= 2
    assert spear_diffs >= 4
    assert set(shield.starting_xi_ids) != set(spear.starting_xi_ids)
