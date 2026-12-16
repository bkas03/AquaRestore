"""Batch evaluate a directory of images; references matched by exact filename."""
import argparse
import csv
from pathlib import Path
from enhancement import PRESETS, enhance
from quality import indicators, full_reference
from image_io import decode_image, resize_for_processing, encode_image

EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--preset",choices=list(PRESETS),default="Balanced")
    args=parser.parse_args()
    if not args.input.is_dir():
        parser.error("Input folder does not exist")
    if args.reference and not args.reference.is_dir():
        parser.error("Reference folder does not exist")
    if args.output.resolve()==args.input.resolve() or (args.reference and args.output.resolve()==args.reference.resolve()):
        parser.error("Output folder must be separate from input/reference")
    files=sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        parser.error("No supported images found")
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in files:
        try:
            raw=decode_image(path.read_bytes())
            image=resize_for_processing(raw)
            result=enhance(image,PRESETS[args.preset])
            row={"filename":path.name,"preset":args.preset,"reference_status":"not provided"}
            for name,before in indicators(image).items():
                row[f"{name} original"]=before
            for name,after in indicators(result).items():
                row[f"{name} enhanced"]=after
            if args.reference:
                ref_path=args.reference/path.name
                row["reference_status"]="missing"
                if ref_path.is_file():
                    try:
                        ref=decode_image(ref_path.read_bytes())
                        if ref.shape!=raw.shape:
                            row["reference_status"]="size mismatch"
                        else:
                            ref=resize_for_processing(ref)
                            for label,arr in [("original",image),("enhanced",result)]:
                                for name,val in full_reference(arr,ref).items():
                                    row[f"{name} {label}"]=val
                            row["reference_status"]="matched; alignment assumed"
                    except Exception as exc:
                        row["reference_status"]=f"invalid reference: {exc}"
            (args.output/(path.name+".enhanced.png")).write_bytes(encode_image(result))
            rows.append(row)
            print("OK",path.name)
        except Exception as exc:
            rows.append({"filename":path.name,"error":str(exc)})
            print("ERROR",path.name,exc)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (args.output/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to {args.output}")

if __name__=="__main__":
    main()
