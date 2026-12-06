#!/bin/bash
set -e
cslc ./layout.csl --arch wse3 --fabric-dims=11,6 --fabric-offsets=4,1 --memcpy --channels=1 -o out
cs_python run.py --name out
