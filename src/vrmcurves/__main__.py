"""VRMCurves Command Line Interface

"""
import sys
import argparse

description = """VRMCurves - VRM曲線計算機

VRMのフレキシブル部品に対応した計算機能を提供します。
"""

parser = argparse.ArgumentParser(description=description)

parser.add_argument("radius", help="curve radius", type=float)
parser.add_argument("angle", help="curve angle", type=float)
parser.add_argument("-b", "--base", help="base radius of transition curve calculation", type=float)
args = parser.parse_args()
print("argparse test")

print(args)
