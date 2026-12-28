"""Extract clock-related columns from Trial 2, Zenodo doi:10.5281/zenodo.20379242.
Run from the project root with --archive 2026_04_20_datasets.zip to use the full download.
Alternatively use --prefixes DIR with the named ZIP byte ranges in april_timestamps.json.
"""
from pathlib import Path
import argparse
import json
import struct
import zlib
import hashlib
from zipfile import ZipFile
from extract_field import fields, write_rows

NAMES = [
    "datasets/usv1/usv1_mote_1_rms_log_2026_04_20-15_25_24.csv",
    "datasets/usv2/usv2_mote_1_rms_log_2026_04_20-15_25_24.csv",
    "datasets/usv3/usv3_mote_2_rms_log_2026_04_20-15_25_27.csv"
]
STARTS=[37574873,116336722,230875010]
URL="https://zenodo.org/api/records/20379242/files/2026_04_20_datasets.zip/content"


def extract(prefixes, archive, dest):
    meta={"url":URL,"citation":"Ingeniarius, Lda, OpenSwarm PoC 3 v1, doi:10.5281/zenodo.20379242, CC BY 4.0",
          "archive_md5_as_published":"318be1fea519338679a0710b10acf85a",
          "transformation":"CSV timestamp (ns) and utc_time (ms), first 512 data rows, one-based row index excluding header. No audio or location fields retained.",
          "members":{}}
    rows=[]
    for j,(name,start) in enumerate(zip(NAMES,STARTS),1):
        node=f"usv{j}"
        if archive:
            with ZipFile(archive) as z:
                if z.getinfo(name).header_offset!=start: raise ValueError("Unexpected ZIP member offset")
            with archive.open("rb") as f:
                f.seek(start)
                buf=f.read(7000000)
        else:
            buf=(prefixes/f'april-usv{j}.bin').read_bytes()+(prefixes/f'april-usv{j}-extra.bin').read_bytes()
        magic,_,_,method,_,_,_,_,_,n,x=struct.unpack_from('<4s5H3I2H',buf)
        if (len(buf)!=7000000 or magic!=b'PK\x03\x04' or method!=8 or buf[30:30+n].decode()!=name):
            raise ValueError(name)
        raw=zlib.decompressobj(-15).decompress(buf[30+n+x:])
        rec=fields(raw,node)
        if len(rec)!=512:raise ValueError((name,len(rec)))
        meta['members'][node]=dict(member=name,byte_range_inclusive=[start,start+len(buf)-1],
              sha256=hashlib.sha256(buf).hexdigest(),n_rows=len(rec))
        rows.extend(rec)
    write_rows(dest,rows)
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--archive',type=Path)
    group.add_argument('--prefixes',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    extract(a.prefixes,a.archive,a.output)
