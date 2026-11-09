#!/usr/bin/env python3
"""Compatibility entry point for the standalone gripper CLI."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/ctag2f90_driver'))
from ctag2f90_driver.modbus import Gripper, crc
from ctag2f90_driver.cli import main

if __name__ == '__main__':
    main()
