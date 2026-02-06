import os
import sys

import pytest


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main as backend_main  # noqa: E402


@pytest.mark.parametrize(
    "target_type,expected_folder,forbidden_folders",
    [
        ("aliance", "aliances", {"associations", "habitats"}),
        ("association", "associations", {"aliances", "habitats"}),
        ("association_10", "associations", {"aliances", "habitats"}),
        ("habitat", "habitats", {"aliances", "associations"}),
    ],
)
def test_paths_not_mixed_by_target(target_type, expected_folder, forbidden_folders):
    for region, targets in backend_main.MODEL_REGISTRY.items():
        if target_type not in targets:
            continue
        paths = targets[target_type]
        for key in ("model", "encoder", "universe"):
            path_value = paths[key].replace("\\", "/")
            assert f"/{expected_folder}/" in path_value, (
                f"{region}:{target_type}:{key} "
                f"should point to '{expected_folder}' but got '{path_value}'"
            )
            for bad in forbidden_folders:
                assert f"/{bad}/" not in path_value, (
                    f"{region}:{target_type}:{key} "
                    f"must not point to '{bad}' but got '{path_value}'"
                )


def test_association_alias_points_to_same_config():
    for region, targets in backend_main.MODEL_REGISTRY.items():
        if "association_10" in targets:
            assert "association" in targets
            assert targets["association"] is targets["association_10"], (
                f"{region}: association alias is not the same config"
            )


def test_region_alias_normalization():
    normalized = backend_main._normalize_region("Asturias Cantabria Galicia")
    assert normalized == "galicia_asturias_cantabria"


def test_thesaurus_files_loaded():
    assert backend_main.THESAURUS, "Association thesaurus should not be empty"
    assert backend_main.ALIANCE_THESAURUS, "Aliance thesaurus should not be empty"


def test_association_keys_are_numeric():
    non_numeric = [
        key for key in backend_main.THESAURUS.keys() if not str(key).isdigit()
    ]
    assert non_numeric == [], (
        f"Association thesaurus has non-numeric keys: {non_numeric[:5]}"
    )


def test_aliance_keys_have_prefix():
    non_prefixed = [
        key
        for key in backend_main.ALIANCE_THESAURUS.keys()
        if not str(key).upper().startswith("L")
    ]
    assert non_prefixed == [], f"Aliance thesaurus has non-L keys: {non_prefixed[:5]}"


def test_lookup_uses_expected_thesaurus():
    aliance_label = "L000"
    aliance_name = backend_main.lookup_readable_name(
        aliance_label, backend_main.ALIANCE_THESAURUS
    )
    assoc_name = backend_main.lookup_readable_name(
        aliance_label, backend_main.THESAURUS
    )
    assert aliance_name is not None, "Aliance label should resolve in aliance thesaurus"
    assert assoc_name is None, (
        "Aliance label should not resolve in association thesaurus"
    )

    assoc_label = next(iter(backend_main.THESAURUS.keys()))
    assoc_name = backend_main.lookup_readable_name(assoc_label, backend_main.THESAURUS)
    assert assoc_name is not None, (
        "Association label should resolve in association thesaurus"
    )
