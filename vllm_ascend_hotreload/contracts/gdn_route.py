"""Validate recorded GDN decode coverage using value evidence only."""
SITE = "gdn.fused_gating"


def _decode_only(descriptors):
    return bool(descriptors) and all(
        item["kind"] == "full" and item["owner"] == "target"
        and item["fields"].get("uniform_token_count") == 1
        and item["fields"].get("num_reqs") == item["num_tokens"]
        for item in descriptors.values())


def label(i):
    return "recurrent_gated_delta_rule:" + str(i)


def verify(layers, spec, row):
    graph = row["graph"]
    members = row["member_recordings"]
    if (type(layers) is not int or layers < 1 or layers > 8192
            or spec["kind"] != "triton" or spec["site"] != SITE
            or not _decode_only(graph["descriptors"]) or set(members) != set(graph["descriptors"])
            or row["capture_hits"] != 0 or row["recordings"] != {k: layers for k in members}):
        raise ValueError("unproven GDN decode routing")
    expected = {label(i) for i in range(layers)}
    if any(set(record) != expected or any(type(n) is not int or n != 1 for n in record.values())
           for record in members.values()):
        raise ValueError("partial or repeated fused GDN recording")
