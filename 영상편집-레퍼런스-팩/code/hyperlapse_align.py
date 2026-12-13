#!/usr/bin/env python3
"""
하이퍼랩스 사진 자동 정렬 → 영상 내보내기

촬영법 (레퍼런스 R12, @andras.ra):
  1. 휴대폰 화면에 투명 테이프를 붙이고 랜드마크 위치를 펜으로 표시한다.
  2. 표시를 랜드마크에 맞추고 사진 촬영 → 한 걸음 전진 → 반복.
  3. 이 스크립트로 사진들을 첫 장 기준으로 정렬해 영상으로 만든다.

사용법:
  pip install opencv-python numpy
  python hyperlapse_align.py photos/ -o hyperlapse.mp4 --fps 12

동작:
  - ORB 특징점 매칭 + 호모그래피로 각 사진을 첫 장에 정렬한다.
  - 정렬로 생기는 검은 테두리를 피하려고 중앙 90%만 크롭한다.
  - 매칭에 실패한 사진은 원본 그대로 사용하고 경고를 출력한다.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np


def align_to_reference(ref_gray, img, orb, matcher):
    """img를 기준 이미지(ref_gray)에 맞춰 워핑한다. 실패하면 None."""
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = orb.detectAndCompute(gray, None)
    if des is None or des_ref is None:
        return None
    matches = matcher.knnMatch(des, des_ref, k=2)
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
    if len(good) < 12:
        return None
    src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None:
        return None
    h, w = ref_gray.shape
    return cv2.warpPerspective(img, homography, (w, h))


def main():
    parser = argparse.ArgumentParser(description="하이퍼랩스 사진 정렬 → mp4")
    parser.add_argument("input_dir", help="사진이 든 폴더 (파일명 순으로 정렬됨)")
    parser.add_argument("-o", "--output", default="hyperlapse.mp4")
    parser.add_argument("--fps", type=float, default=12.0, help="재생 속도 (기본 12)")
    parser.add_argument("--crop", type=float, default=0.9,
                        help="중앙 크롭 비율 0~1 (기본 0.9, 테두리 제거용)")
    args = parser.parse_args()

    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
        for p in glob.glob(os.path.join(args.input_dir, ext))
    )
    if len(paths) < 2:
        sys.exit("사진이 2장 이상 필요합니다.")

    first = cv2.imread(paths[0])
    if first is None:
        sys.exit(f"첫 사진을 읽을 수 없습니다: {paths[0]}")
    ref_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    h, w = ref_gray.shape
    cw, ch = int(w * args.crop), int(h * args.crop)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    # mp4 인코더는 짝수 해상도를 요구한다
    cw, ch = cw - cw % 2, ch - ch % 2

    orb = cv2.ORB_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (cw, ch)
    )
    if not writer.isOpened():
        sys.exit("영상 파일을 열 수 없습니다. 코덱/경로를 확인하세요.")

    for i, path in enumerate(paths):
        img = cv2.imread(path)
        if img is None:
            print(f"건너뜀 (읽기 실패): {path}")
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        aligned = img if i == 0 else align_to_reference(ref_gray, img, orb, matcher)
        if aligned is None:
            print(f"정렬 실패, 원본 사용: {path}")
            aligned = img
        writer.write(aligned[y0:y0 + ch, x0:x0 + cw])
        print(f"{i + 1}/{len(paths)} {os.path.basename(path)}")

    writer.release()
    print(f"완료: {args.output} ({len(paths)}장, {args.fps}fps)")


if __name__ == "__main__":
    main()
