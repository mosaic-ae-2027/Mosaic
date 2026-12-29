from gmm.memory.shrink_planner import ShrinkPlanner


def test_migration_plan_emits_each_list_at_most_once() -> None:
    migrations = []
    donatable = {
        0: [
            (0.1, 12, 20, 1),
            (0.2, 12, 20, 2),
            (0.3, 13, 20, 3),
        ]
    }

    moved = ShrinkPlanner._migrate_until(
        src=0,
        dst=1,
        target_move=60,
        tolerance=0,
        donatable=donatable,
        migrations=migrations,
    )

    assert moved == 40
    assert [step.list_id for step in migrations] == [12, 13]
