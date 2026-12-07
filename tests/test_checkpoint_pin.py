"""The ALOHA checkpoint is pinned to the revision every published number used."""


def test_default_aloha_checkpoint_is_pinned_to_the_published_revision():
    from jetlag.backends.lerobot_act import (
        ACT_ALOHA_REVISION,
        ACT_ALOHA_TRANSFER_CUBE,
        resolve_revision,
    )

    assert resolve_revision(ACT_ALOHA_TRANSFER_CUBE, None) == ACT_ALOHA_REVISION
    assert ACT_ALOHA_REVISION.startswith("ba73b2766f13")
    assert resolve_revision(ACT_ALOHA_TRANSFER_CUBE, "main") == "main"
    assert resolve_revision("someone/other_policy", None) is None
