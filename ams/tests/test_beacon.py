from ams.beacon import (
    SemanticGenerationBeaconWriter,
    read_semantic_generation,
)


def test_cross_process_generation_beacon_is_self_validating(tmp_path):
    path = tmp_path / "generation.beacon"
    writer = SemanticGenerationBeaconWriter(path)
    try:
        writer.write(0)
        assert read_semantic_generation(path) == 0
        writer.write(17)
        assert read_semantic_generation(path) == 17
    finally:
        writer.close()
