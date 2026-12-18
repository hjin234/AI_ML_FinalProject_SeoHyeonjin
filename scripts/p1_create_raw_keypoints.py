# scripts/p1_create_raw_keypoints.py
# 영상(mp4) → MediaPipe 3D 키포인트(npz) 추출

import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True) #두 폴더가 없으면 생성

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False, #not image set, 연속 영상 -> 이전 프레임 추적 정보 활용
    model_complexity=2, #가장 정교한 pose model
    smooth_landmarks=True, #관절점 흔들림 방지
    enable_segmentation=False, #사람 영역 분할 기능 사용 X
    min_detection_confidence=0.5, #인식 신뢰도 0.5 이상이어야 관절점 추출
    min_tracking_confidence=0.5 #추적 신뢰도 낮아지면 다시
)

#HandLandmarker -> 손가락 인식
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=os.path.join(ROOT, "hand_landmarker.task")
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
)

def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"): #dir_path: 결과 .npz 저장할 폴더
    cap = cv2.VideoCapture(video_path) #VideoCapture -> 영상 읽기
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) #전체 프레임 수
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("영상 FPS를 읽을 수 없습니다.")
    
    pose_rows = [] #관절점 데이터를 행 단위로 임시 저장
    hand_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0 #현재 프레임 번호
    
    previous_timestamp_ms = -1

    with HandLandmarker.create_from_options(hand_options) as landmarker:

        while True:
            ret, frame = cap.read() #cap.read() -> 다음 프레임 읽기 ret -> 읽기 성공 여부
            if not ret:
                break
            
            # 오른쪽으로 90도 회전
            # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #OpenCV는 BGR, MediaPipe는 RGB -> BGR2RGB
            res = pose_model.process(rgb) #포즈 추론 실행 -> res에 결과
            
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            timestamp_ms = max(
            round(frame_idx * 1000 / fps),
            previous_timestamp_ms + 1,
            )
            previous_timestamp_ms = timestamp_ms

            hand_result = landmarker.detect_for_video(
                mp_image, timestamp_ms
            )


            if res.pose_world_landmarks: #포즈 검출되지 않은 프레임 저장 X
                for i, lm in enumerate(res.pose_world_landmarks.landmark): #BlazePose의 33개 랜드마크 반복 #lm: 하나의 랜드마크 객체(위치, 가시성 정보)
                    pose_rows.append({
                        "frame": frame_idx, #해당 관절점이 나온 프레임 번호
                        "landmark": i, #랜드마크 번호
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })
            #몸 좌표가 있어야 몸의 손목에 손을 붙일 수 있음
            if res.pose_world_landmarks:
                body_landmarks = res.pose_world_landmarks.landmark

                for world_landmarks, handedness in zip(
                    hand_result.hand_world_landmarks,
                    hand_result.handedness,
                ):
                    side = handedness[0]
                    is_left = side.category_name == "Left"
                    hand_id = 0 if is_left else 1

                    body_wrist = body_landmarks[15 if is_left else 16] #Pose의 왼손목: 15, 오른손목: 16

                    hand_wrist = world_landmarks[0] #HandLandmarker의 손목: 0

                    for landmark_id, lm in enumerate(world_landmarks):
                        #손목 기준 상대 위치 → 몸 좌표에 배치
                        x = lm.x - hand_wrist.x + body_wrist.x
                        y = lm.y - hand_wrist.y + body_wrist.y
                        z = lm.z - hand_wrist.z + body_wrist.z

                        hand_rows.append([
                            frame_idx,
                            hand_id,
                            landmark_id,
                            x,
                            -y,  #몸 저장 코드와 동일하게 Y축 반전
                            z,
                            side.score,
                        ])

            frame_idx += 1
            pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    df = pd.DataFrame(pose_rows)

    # 손 검출이 없어도 (0, 7) 형태로 저장
    hand_data = np.asarray(
        hand_rows, dtype=np.float64
    ).reshape(-1, 7)

    out_path = f"{dir_path}/{name}.npz"

    np.savez(
        out_path,
        data=df.reindex(columns=["frame", "landmark", "x", "y", "z", "visibility"]).to_numpy(dtype=float),
        fps=np.float64(fps),
        frame_count=np.int64(frame_idx),  # 실제 읽은 프레임 수: 끝부분 검출 누락도 복원 가능
        hand_data=hand_data,      # 손 데이터 추가
        hand_columns=np.array([
            "frame",
            "hand_id",
            "landmark",
            "x",
            "y",
            "z",
            "handedness_score",
        ]),
    )

    print(f"📌 Saved 3D keypoints → {out_path}") #(검출 프레임 수 × 33, 6)

def main():
    # (영상 폴더, 저장 폴더): 학습용 s1, 테스트용 s2
    jobs = [
        (RAW_VIDEO_DIR, RAW_KEYPOINT_DIR),
        (TEST_VIDEO_DIR, RAW_TEST_DIR),
    ]

    for video_dir, out_root in jobs:
        if not os.path.isdir(video_dir):
            print(f"⚠️ 영상 폴더 없음, 건너뜀: {video_dir}")
            continue

        for filename in sorted(os.listdir(video_dir)):
            if not filename.lower().endswith(".mp4"):
                continue

            video_path = os.path.join(video_dir, filename)
            name = os.path.splitext(filename)[0]

            # 파일 이름 앞부분(hook_s1_front_01 → hook)으로 클래스 폴더 결정
            # p2가 data/raw_keypoints/<class>/*.npz 구조로 읽기 때문
            class_name = name.split("_")[0]
            out_dir = os.path.join(out_root, class_name)
            os.makedirs(out_dir, exist_ok=True)

            # 영상마다 이전 영상의 포즈 추적 상태 초기화
            pose_model.reset()

            extract_3d_keypoints(video_path, out_dir, name)

if __name__ == "__main__": #이 파일을 직접 실행할 때만 main() 실행
    main()
