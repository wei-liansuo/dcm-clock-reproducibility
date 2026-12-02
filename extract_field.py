
"""Read timestamp-only rows from official Zenodo March CSVs or their ZIP member prefixes."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile
import zlib

ENTRY_NAMES = {
    "usv1": "datasets_2026_03_04/usv1_mote_1_rms_log_2026_03_04-11_09_06.csv",
    "usv2": "datasets_2026_03_04/usv2_mote_1_rms_log_2026_03_04-11_09_07.csv",
    "usv3": "datasets_2026_03_04/usv3_mote_2_rms_log_2026_03_04-11_09_08.csv",
}
ZIP_URL = "https://zenodo.org/records/20379242"
ZIP_MD5 = "bace5bae0c8c3f698e67e2e90fff34ba"
RANGE_SOURCE = "https://zenodo.org/api/records/20379242/files/2026_03_04_datasets.zip/content"
LIMIT = 512


def fields(data, node):
    lines = data.split(b"\n")
    assert lines[0].split(b",", 3)[:3] == [b"node_id",b"timestamp",b"utc_time"], node
    rows = []
    for i, line in enumerate(lines[1:-1][:LIMIT],1):
        _, ros, mesh, _ = line.split(b",",3)
        rows.append((node,i,int(ros),int(mesh)))
    assert 0 < len(rows) <= LIMIT
    return rows


def from_prefix(path, node, offset):
    blob = path.read_bytes()[offset:]
    magic, _, _, method, _, _, _, _, _, n, extra = struct.unpack_from("<4s5H3I2H",blob)
    assert magic == b"PK\x03\x04" and method == 8
    assert blob[30:30+n].decode("utf-8") == ENTRY_NAMES[node]
    raw = zlib.decompressobj(-15).decompress(blob[30+n+extra:])
    return fields(raw,node)


def staging_extract(stage, output):
    sources = {
        "usv1": (stage/"usv1_prefix.bin",0,68805325),
        "usv2": (stage/"openswarm_march.zip",82,0),
        "usv3": (stage/"usv3_prefix.bin",0,46629819),
    }
    rows, meta = [], {}
    for node,(local,header,origin) in sources.items():
        chunk = local.read_bytes()
        run = from_prefix(local,node,header)
        rows.extend(run)
        meta[node] = {
            "member":ENTRY_NAMES[node],"rows":len(run),
            "byte_range_inclusive":[origin,origin+len(chunk)-1],
            "source_sha256":sha256(chunk).hexdigest(),
        }
    write_rows(output, rows)
    output.with_suffix(".json").write_text(json.dumps({
        "source":ZIP_URL,"archive":"2026_03_04_datasets.zip","archive_md5":ZIP_MD5,
        "range_url":RANGE_SOURCE,"rows_per_member_cap":LIMIT,"members":meta,
        "columns":{"ros_timestamp_ns":"CSV timestamp","mesh_timestamp_ms":"CSV utc_time"},
    },indent=2)+"\n",encoding="utf-8")


def write_rows(output, rows):
    with output.open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("logger","csv_line_id","ros_timestamp_ns","mesh_timestamp_ms"))
        writer.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path)
    source.add_argument("--staging-prefixes",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.archive:
        rows = []
        with ZipFile(args.archive) as z:
            for node,name in ENTRY_NAMES.items():
                with z.open(name) as f:
                    first = b"".join(f.readline() for _ in range(LIMIT+1))
                rows.extend(fields(first,node))
        write_rows(args.output,rows)
    else:
        staging_extract(args.staging_prefixes,args.output)

