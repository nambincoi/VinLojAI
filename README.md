Zalo AI Challenge 2025 – Drone Target Localization (Top 75, ST-IoU 0.485)

This repository contains my solution for the Zalo AI Challenge 2025 – Drone-based Target Object Localization.

The task: given 3 reference images of a target object (backpack, box, lifering, …) and a drone video, the model must predict when and where the object appears, as a sequence of bounding boxes over time.

Track: Drone Instance Localization (qualification round)

Metric: 3D Spatio–Temporal IoU (ST-IoU)

Best score: 0.485 ST-IoU on the public leaderboard

Final standing: Top 75 team

1. Problem & Metric
Task

For each video:

Input:

object_images/ – 3 ground-view images of the target object

drone_video.mp4 – 3–5 minute drone footage (25 FPS) of a search area

Output:

A list of bounding boxes {frame, x1, y1, x2, y2} for frames where the object appears

Submission format (per video):

{
  "video_id": "BlackBox_0",
  "detections": [
    {
      "bboxes": [
        {"frame": 370, "x1": 422, "y1": 310, "x2": 470, "y2": 355},
        {"frame": 371, "x1": 424, "y1": 312, "x2": 468, "y2": 354}
      ]
    }
  ]
}

Metric – ST-IoU

The organizers use Spatio–Temporal IoU (ST-IoU):

Treat the object across time as a space–time volume.

A prediction gets credit only if both:

the frame timing is correct, and

the bounding box overlaps well with ground-truth.

The leaderboard score is the mean ST-IoU across all evaluation videos.

2. Overview of the Pipeline

I use a 2-stage pipeline:

Class-agnostic proposals with YOLOv12l

Target-specific embedding + stable tracker:

On-the-fly fine-tuning of an EfficientNet-B0 embedding network using the 3 reference images + mined negatives from the same video.

Cosine similarity between candidate crops and a reference embedding.

A temporal tracker with EMA smoothing and hysteresis to enforce temporal continuity and reduce flicker.

High-level diagram:

3 ref images → EmbNet fine-tune → reference embedding (ref_emb)
                 ↑
                 │
       negatives from video (background crops)

video frames → YOLO proposals → candidate crops → EmbNet → similarity to ref_emb → 
                          stable temporal tracker → final bbox sequence

3. Components in Detail
3.1 YOLO-based Proposals

Backbone: YOLOv12l (loaded via ultralytics.YOLO)

Trained separately as a general object detector on challenge data (single class: “object”)

Used in this pipeline as class-agnostic proposal generator:

For each frame, YOLO outputs multiple candidate boxes.

These candidates are then filtered / re-scored by the embedding network + tracker.

Key config (in code):

YOLO_WEIGHTS = "/kaggle/input/weights/best.pt"
IMG_SIZE     = 960
YOLO_CONF    = 0.15

3.2 Embedding Network & On-the-Fly Fine-tuning

I use a lightweight Embedding Network built on top of EfficientNet-B0:

class EmbNet(nn.Module):
    def __init__(self, backbone="efficientnet_b0", emb_dim=256):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        in_dim = self.backbone.num_features
        self.fc = nn.Linear(in_dim, emb_dim)
    def forward(self, x):
        e = self.backbone(x)
        e = self.fc(e)
        return torch.nn.functional.normalize(e, dim=1)


Idea:
Instead of training one big model for all objects, I do per-video personalization:

For each video / target object:

Load the 3 reference images from object_images/.

Sample negatives (background crops) from the same video to act as “non-target” examples.

Fine-tune only the FC layer of EmbNet using:

CosineEmbeddingLoss on (anchor, positive) pairs from augmented ref images.

TripletMarginLoss on (anchor, positive, negative) triplets with background crops.

Code snippet (negatives):

def ensure_negatives(sample_dir, n_frames=80, n_neg_per_frame=1, crop=128):
    base = os.path.basename(sample_dir.rstrip("/"))
    neg_dir = os.path.join("/kaggle/working/negatives", base)
    os.makedirs(neg_dir, exist_ok=True)
    # sample random frames from drone_video.mp4 and save random crops as negatives


Fine-tuning loop (simplified):

def finetune_target_onthefly(sample_dir, ...):
    # 1) load ref images
    # 2) freeze backbone, train only fc layer
    # 3) stage A: cosine loss to pull ref images together
    # 4) stage B: triplet loss with mined negatives for discrimination
    # 5) encode ref_emb = mean embedding of all ref images
    return model, ref_emb


This makes the embedding target-specific, adapting to each new object in only a few hundred gradient steps.

3.3 Encoding & Similarity

For each candidate box from YOLO:

Crop the RGB patch from the frame.

Apply the same transforms used for ref images:

tf_enc_np = T.Compose([
    T.ToPILImage(),
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
])


Forward through EmbNet to get a normalized embedding.

Compute cosine similarity with ref_emb:

emb = encode_img(crop, model, device)  # normalized
sim = torch.dot(emb, ref_emb).item()   # cosine similarity


These similarity scores are then fed into the tracker.

3.4 Stable Temporal Tracker (Pipeline A)

Instead of treating each frame independently, I maintain a single-track state machine with:

EMAs for similarity and box coordinates.

Hysteresis thresholds:

SIM_HIGH – to start tracking

SIM_LOW – to stop tracking

Gap filling for short occlusions.

IoU-based continuity: favor boxes close to previous box.

Key hyperparameters:

SIM_HIGH   = 0.55   # start tracking when sim_ema >= SIM_HIGH
SIM_LOW    = 0.45   # stop tracking when sim_ema < SIM_LOW
ALPHA_SIM  = 0.35   # EMA factor for similarity
ALPHA_BOX  = 0.30   # EMA for box coordinates
GAP_MAX    = 6      # tolerate up to 6 missed frames
LAMBDA_IOU = 0.20   # weight to penalize (1 - IoU) in scoring
VOTE_WIN   = 5      # temporal voting window
VOTE_MIN   = 3      # min hits in the window to allow gap-fill


Core logic inside infer_sample_v2():

For each frame:

Get YOLO boxes.

For each box:

Compute sim vs ref_emb.

Compute a score combining similarity and IoU with last box:

score = sim - LAMBDA_IOU * (1.0 - iou_xyxy(last_box, candidate_box))


Pick the best candidate (highest score).

Update EMA(similarity) and EMA(box).

Use hysteresis and gap filling to decide whether to:

Start a new track,

Extend the current track, or

End tracking.

This helps convert noisy frame-level detections into a smooth, temporally consistent tube of bounding boxes – which is exactly what ST-IoU rewards.

4. Visualization & Evaluation
4.1 Visualization Script

To debug and understand failure cases, I wrote a viz_overlays.py script that:

Loads:

a video (drone_video.mp4),

predictions JSON,

and optionally ground-truth annotations.

Overlays:

GT boxes in red

Pred boxes in green, with best IoU per frame

Outputs:

A set of annotated PNGs per frame.

An overlay MP4 video.

Example usage (training / observing set):

VIDEO_PATH = "train/samples/Backpack_0/drone_video.mp4"
VIDEO_ID   = "Backpack_0"
GT_JSON    = "train/annotations/annotations.json"
PRED_JSON  = "predictions.json"
OUT_DIR    = "viz/Backpack_0"


This was crucial for:

Seeing where the tracker drifts.

Checking false positives / false negatives frame-by-frame.

Manually tuning SIM_HIGH, SIM_LOW, GAP_MAX, etc.

5. How to Run (Kaggle-style)
5.1 Dependencies
pip install ultralytics timm opencv-python torch torchvision tqdm

5.2 Run Inference on Public Test Set
PATH_DATA = "/kaggle/input/zalo-ai-challenge/public_test/public_test/samples"
OUT_JSON  = "/kaggle/working/submission.json"

subs = []
for name in sorted(os.listdir(PATH_DATA)):
    path = os.path.join(PATH_DATA, name)
    if not os.path.isdir(path): 
        continue
    dets = infer_sample_v2(path)  # pipeline A (YOLO + EmbNet + tracker)
    subs.append({
        "video_id": name,
        "detections": [dets] if dets["bboxes"] else []
    })

with open(OUT_JSON, "w") as f:
    json.dump(subs, f, indent=2)
print("✅ Saved submission:", OUT_JSON)


This produces a submission file ready to upload to the competition.

5.3 Example: Single Video (Debug)

For a single sample, e.g. BlackBox_0:

VIDEO_ID  = "BlackBox_0"
SAMPLE_DIR = f"/kaggle/input/zalo-ai-challenge/public_test/public_test/samples/{VIDEO_ID}"

dets = infer_sample_v2(SAMPLE_DIR)
print(VIDEO_ID, "→ #bboxes:", len(dets["bboxes"]))

6. Results & Discussion

Score: ~0.485 ST-IoU on the public leaderboard.

Standing: Top 75 in the qualification round.

Key strengths:

Instance-specific adaptation per video using only 3 reference images (few-shot).

A relatively lightweight model (EfficientNet-B0 + YOLO) that can move toward Jetson deployment.

Temporal smoothing & hysteresis help align well with ST-IoU’s spatio-temporal nature.

Limitations / Future work:

Robustness to extremely small objects and heavy occlusions is still limited.

The embedding backbone could be upgraded to a multi-view / aerial-pretrained model (e.g. CLIP/Vision Transformer).

More advanced multi-object or multi-hypothesis trackers (e.g. multi-path tracking, particle filters, or transformer-based tracking) could further improve stability.

7. Acknowledgements

Zalo AI Challenge organizers for providing the dataset and evaluation server.

Open-source libraries:

Ultralytics YOLO

timm

PyTorch, torchvision, OpenCV, tqdm.
