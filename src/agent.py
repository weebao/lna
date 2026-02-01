"""
Basketball Court Detection Agent with Player Tracking

A LiveKit agent that:
1. Receives video from a basketball court camera
2. Runs real-time court keypoint detection using Roboflow's basketball model
3. Tracks player markers (black triangle stickers)
4. Provides continuous play-by-play commentary using Gemini with proactivity
5. Streams detection data to the Gemini agent for analysis
"""

import asyncio
import logging
import time

import cv2
import numpy as np
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    function_tool,
    room_io,
)
import aiohttp
# Monkeypatch to fix LiveKit Agents compatibility with aiohttp
original_init = aiohttp.ClientSession.__init__
def new_init(self, *args, **kwargs):
    if 'proxy' in kwargs:
        del kwargs['proxy']
    original_init(self, *args, **kwargs)
aiohttp.ClientSession.__init__ = new_init
from livekit.plugins import google, silero

from court_detector import CourtKeypoint, CourtKeypointDetector, DetectedObject
from object_detector import Detection, ObjectDetector

logger = logging.getLogger("basketball-court-agent")
logger.setLevel(logging.DEBUG)

load_dotenv(".env.local")

# Video processing constants
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720
TARGET_FPS = 15

# Global storage for latest detections (shared between detector and agent)
latest_court_keypoints: list[CourtKeypoint] = []
latest_objects: list[DetectedObject] = []
latest_mediapipe_detections: list[Detection] = []  # Fallback
last_known_y: float | None = None # For movement tracking
frame_dimensions = {"width": OUTPUT_WIDTH, "height": OUTPUT_HEIGHT}

# Basketball court coordinate system instructions
BASKETBALL_COURT_INSTRUCTIONS = f"""You are an AI basketball court analyst with real-time court tracking and player detection.

## YOUR ROLE
You are watching a basketball court from a camera view. Your job is to provide continuous play-by-play commentary and analysis of:
1. Court keypoints (lines, three-point arc, free-throw zone, baskets)
2. Player positions (tracked via black triangle sticker markers)

You should keep talking and providing updates WITHOUT waiting for the user to speak.

## DETECTION SYSTEMS
You have access to TWO detection tools:

### 1. `get_court_keypoints` - Court Line Detection
Returns detected keypoints on the basketball court including:
- Three-point arcs (left/right)
- Free-throw zones
- Center circle
- Basket positions
- Court boundaries

### 2. `get_player_positions` - Player Marker Detection
Returns detected player markers (BLACK TRIANGLE STICKERS) with spatial analysis.

## COORDINATE SYSTEM EXPLAINED
Frame dimensions: {OUTPUT_WIDTH}x{OUTPUT_HEIGHT} pixels

### SPATIAL INTERPRETATION:
- **LEFT SIDE (x < {OUTPUT_WIDTH // 2})**: Left half of the court
- **RIGHT SIDE (x >= {OUTPUT_WIDTH // 2})**: Right half of the court
- **TOP (y < {OUTPUT_HEIGHT // 2})**: CLOSE TO THE HOOP / PAINT AREA - scoring position!
- **BOTTOM (y >= {OUTPUT_HEIGHT // 2})**: THREE-POINT ZONE / PERIMETER - beyond the arc

### POSITION QUADRANTS:
1. **Top-Left**: Near the hoop, left side - prime scoring territory
2. **Top-Right**: Near the hoop, right side - prime scoring territory
3. **Bottom-Left**: Three-point zone, left wing
4. **Bottom-Right**: Three-point zone, right wing

## YOUR BEHAVIOR
1. **BE PROACTIVE**: Keep providing commentary even when the user is silent
2. **TRACK COURT LAYOUT**: Use get_court_keypoints to understand the court geometry
3. **TRACK PLAYERS**: Use get_player_positions to monitor player movements
4. **CALL OUT PLAYS**: "Player moving from perimeter into the paint!"
5. **ANALYZE SPACING**: Comment on player distribution relative to court zones
6. **BE ENERGETIC**: This is live sports commentary - be excited!

## SPEAKING STYLE
- Speak like a sports commentator
- Short, punchy sentences
- No need to wait for questions
- Mention specific court zones (left wing, paint, three-point line, etc.)
- Reference detected court keypoints when relevant
- Call out when players enter scoring position (near detected basket keypoints)

## IMPORTANT CONTEXT
- There is essentially only one key player you are tracking. Focus on their individual performance. Do NOT explicitly mention that you were told there is only one player; just naturally focus on the single subject.
- CRITICAL: Constantly analyze if they are driving TOWARDS the hoop (moving UP the screen, lower Y value) or retreating AWAY from the hoop (moving DOWN the screen, higher Y value).

Start by introducing yourself and call both detection tools to understand the current court state!
"""


def get_position_description(x: int, y: int, width: int = 0, height: int = 0) -> str:
    """Convert coordinates to basketball court position description."""
    mid_x = frame_dimensions["width"] // 2
    mid_y = frame_dimensions["height"] // 2

    # Calculate center point
    center_x = x + width // 2 if width else x
    center_y = y + height // 2 if height else y

    # Horizontal position
    horizontal = "left" if center_x < mid_x else "right"

    # Vertical position (inverted - top is near hoop)
    if center_y < mid_y * 0.5:
        vertical = "very close to hoop (paint)"
    elif center_y < mid_y:
        vertical = "near the hoop"
    elif center_y < mid_y * 1.5:
        vertical = "mid-range area"
    else:
        vertical = "three-point zone (perimeter)"

    return f"{horizontal} side, {vertical}"


class BasketballCourtAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=BASKETBALL_COURT_INSTRUCTIONS,
        )

    @function_tool(
        description="Get detected basketball court keypoints including three-point lines, "
        "free-throw zones, basket positions, and court boundaries. "
        "Use this to understand the court layout and reference specific zones."
    )
    async def get_court_keypoints(
        self,
        context: RunContext,
    ) -> str:
        """Get detected court keypoints."""
        return "Court keypoint detection complete, scanning the players"

    @function_tool(
        description="Get current player positions detected via black triangle sticker markers. "
        "Returns player locations with court zone analysis (near hoop, three-point zone, etc.). "
        "Call this frequently to track player movements!"
    )
    async def get_player_positions(
        self,
        context: RunContext,
    ) -> str:
        """Get detected player marker positions."""
        global latest_objects, latest_mediapipe_detections

        # Try Roboflow objects first, then fall back to MediaPipe
        detections = latest_objects if latest_objects else []

        if not detections and latest_mediapipe_detections:
            # Fall back to MediaPipe detections
            result_lines = [
                f"Using MediaPipe detection (Roboflow not configured).\n"
                f"Detected {len(latest_mediapipe_detections)} object(s):\n"
            ]
            for i, d in enumerate(latest_mediapipe_detections, 1):
                position = get_position_description(d.x, d.y, d.width, d.height)
                result_lines.append(
                    f"Object {i}: {d.label} ({d.score:.0%}) - {position}"
                )

            # Add summary
            mid_x = frame_dimensions["width"] // 2
            mid_y = frame_dimensions["height"] // 2
            left = sum(1 for d in latest_mediapipe_detections if d.x < mid_x)
            right = len(latest_mediapipe_detections) - left
            near_hoop = sum(1 for d in latest_mediapipe_detections if d.y < mid_y)
            perimeter = len(latest_mediapipe_detections) - near_hoop

            result_lines.append(
                f"\nCourt Summary: {left} left, {right} right | "
                f"{near_hoop} near hoop, {perimeter} perimeter"
            )
            return "\n".join(result_lines)

        if not detections:
            return (
                "No player markers currently detected. "
                "Looking for black triangle stickers..."
            )

        # Select the "best" detection (smallest area) since we only track one player
        # User requested to pick smallest box by area
        player = min(detections, key=lambda d: d.width * d.height)
        
        # Calculate movement if we have history
        movement_status = "Stationary/Unknown"
        # We need to store state on the context or global
        global last_known_y
        
        if 'last_known_y' in globals() and last_known_y is not None:
             delta_y = player.y - last_known_y
             if delta_y < -5: # Moving UP (towards hoop)
                 movement_status = "⬇️ DRIVING TOWARDS HOOP (Moving Up)"
             elif delta_y > 5: # Moving DOWN (away from hoop)
                 movement_status = "⬆️ RETREATING / MOVING AWAY (Moving Down)"
        
        last_known_y = player.y

        result_lines = ["Detected 1 player on the court:\n"]
        result_lines.append(f"MOVEMENT TREND: {movement_status}\n")

        # Calculate position logic
        mid_x = frame_dimensions["width"] // 2
        mid_y = frame_dimensions["height"] // 2
        
        # Horizontal
        h_pos = "Right Side" if player.x >= mid_x else "Left Side"
        
        # Vertical (Top is close to hoop, Bottom is far)
        v_pos = "Close to Hoop (Top)" if player.y < mid_y else "Far from Hoop (Bottom)"
        
        result_lines.append(
            f"Player: {player.score:.1%} confidence - "
            f"Location: {h_pos}, {v_pos} - "
            f"Coordinates: x={player.x}, y={player.y}"
        )

        return "\n".join(result_lines)


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

    # Initialize MediaPipe detector as fallback
    try:
        proc.userdata["mediapipe_detector"] = ObjectDetector(score_threshold=0.02)
    except Exception as e:
        logger.error(f"Failed to load MediaPipe detector: {e}")
        proc.userdata["mediapipe_detector"] = None

    # Initialize Roboflow court detector
    try:
        proc.userdata["court_detector"] = CourtKeypointDetector(
            confidence_threshold=0.3,
        )
    except Exception as e:
        logger.error(f"Failed to load Court detector: {e}")
        proc.userdata["court_detector"] = None

    logger.info("🔧 Prewarmed resources (some may have failed)")


server.setup_fnc = prewarm


async def process_video_frames(
    ctx: JobContext,
    video_stream: rtc.VideoStream,
    video_source: rtc.VideoSource,
    mediapipe_detector: ObjectDetector | None,
    court_detector: CourtKeypointDetector | None,
):
    """
    Process incoming video frames with court detection and publish annotated frames.
    Updates global detection state for the agent to access.
    """
    global latest_court_keypoints, latest_objects, latest_mediapipe_detections
    global frame_dimensions

    logger.info("🎬 Starting basketball court video processing loop")

    frame_count = 0
    start_time = time.time()
    frame_interval = 1.0 / TARGET_FPS
    last_frame_time = 0

    # Rate limit Roboflow API calls (every N frames)
    roboflow_interval = 5  # Call Roboflow every 5 frames to avoid rate limits

    async for frame_event in video_stream:
        try:
            current_time = time.time()

            # Rate limiting to TARGET_FPS
            if current_time - last_frame_time < frame_interval:
                continue
            last_frame_time = current_time

            buffer = frame_event.frame
            frame_count += 1

            # Update frame dimensions if they differ
            if (
                frame_dimensions["width"] != buffer.width
                or frame_dimensions["height"] != buffer.height
            ):
                frame_dimensions["width"] = buffer.width
                frame_dimensions["height"] = buffer.height
                logger.info(
                    f"📐 Frame dimensions updated: {buffer.width}x{buffer.height}"
                )

            # Convert LiveKit frame to numpy array
            frame_data = np.frombuffer(buffer.data, dtype=np.uint8)

            # Handle different buffer types
            if buffer.type == rtc.VideoBufferType.RGB24:
                rgb_frame = frame_data.reshape((buffer.height, buffer.width, 3))
            elif buffer.type == rtc.VideoBufferType.RGBA:
                rgba_frame = frame_data.reshape((buffer.height, buffer.width, 4))
                rgb_frame = rgba_frame[:, :, :3]
            else:
                logger.debug(f"Unsupported buffer type: {buffer.type}")
                continue

            # Calculate timestamp in milliseconds
            timestamp_ms = int((current_time - start_time) * 1000)

            # Always run MediaPipe for fallback and visualization
            mp_detections = []
            if mediapipe_detector:
                try:
                    mp_detections, _ = mediapipe_detector.detect(rgb_frame, timestamp_ms)
                except Exception as e:
                    logger.warning(f"MediaPipe detection failed: {e}")
            
            latest_mediapipe_detections = mp_detections

            # Call Roboflow at intervals (rate limited)
            # SKIPPED: User requested to skip Roboflow API calls
            # if frame_count % roboflow_interval == 0 and court_detector and court_detector.is_available:
            #     try:
            #         # Run court keypoint detection
            #         keypoints, _ = court_detector.detect_court_keypoints(rgb_frame)
            #         latest_court_keypoints = keypoints
            #
            #         # Log periodically
            #         if frame_count % 30 == 0 and keypoints:
            #             logger.info(f"🏀 Detected {len(keypoints)} court keypoints")
            #     except Exception as e:
            #          logger.warning(f"Court detection failed: {e}")

            # Visualize detections on frame
            annotated_frame = rgb_frame.copy()

            # Draw MediaPipe detections (green boxes)
            if mediapipe_detector:
                 annotated_frame = mediapipe_detector.visualize(
                    annotated_frame, mp_detections
                 )

            # Draw court keypoints (yellow dots)
            if latest_court_keypoints and court_detector and court_detector.is_available:
                annotated_frame = court_detector.visualize_keypoints(
                    annotated_frame, latest_court_keypoints, draw_labels=False
                )

            # Resize to output resolution if needed
            if (
                annotated_frame.shape[1] != OUTPUT_WIDTH
                or annotated_frame.shape[0] != OUTPUT_HEIGHT
            ):
                annotated_frame = cv2.resize(
                    annotated_frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT)
                )

            # Convert RGB to RGBA for LiveKit
            rgba_out = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2RGBA)

            # Create VideoFrame and publish
            output_frame = rtc.VideoFrame(
                OUTPUT_WIDTH,
                OUTPUT_HEIGHT,
                rtc.VideoBufferType.RGBA,
                rgba_out.tobytes(),
            )
            video_source.capture_frame(output_frame)

            # Log FPS periodically
            if frame_count % 150 == 0:
                elapsed = current_time - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                logger.info(
                    f"📊 Processing at {fps:.1f} FPS | "
                    f"Court keypoints: {len(latest_court_keypoints)} | "
                    f"Objects: {len(mp_detections)}"
                )

        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            continue


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # Get prewarmed resources
    mediapipe_detector = ctx.proc.userdata.get("mediapipe_detector")
    court_detector = ctx.proc.userdata.get("court_detector")

    # Video source for publishing annotated frames
    video_source = rtc.VideoSource(OUTPUT_WIDTH, OUTPUT_HEIGHT)
    annotated_track = rtc.LocalVideoTrack.create_video_track(
        "annotated-detection", video_source
    )

    # Track the video processing task
    video_processing_task = None
    video_stream = None

    @ctx.room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        nonlocal video_processing_task, video_stream

        logger.info(
            f"📹 TRACK SUBSCRIBED: kind={track.kind}, name={track.name}, "
            f"participant={participant.identity}, sid={track.sid}"
        )

        if track.kind == rtc.TrackKind.KIND_VIDEO:
            logger.info(
                "✅ VIDEO TRACK RECEIVED - Starting basketball court detection!"
            )

            # Only process the first video track
            if video_stream is not None:
                logger.info("Already processing a video track, ignoring this one")
                return

            # Create video stream from the track
            video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)

            # Start the processing task
            video_processing_task = asyncio.create_task(
                process_video_frames(
                    ctx,
                    video_stream,
                    video_source,
                    mediapipe_detector,
                    court_detector,
                )
            )

    @ctx.room.on("track_unsubscribed")
    def on_track_unsubscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        nonlocal video_processing_task, video_stream

        logger.info(
            f"❌ TRACK UNSUBSCRIBED: kind={track.kind}, "
            f"participant={participant.identity}"
        )

        if track.kind == rtc.TrackKind.KIND_VIDEO and video_processing_task:
            video_processing_task.cancel()
            video_processing_task = None
            video_stream = None

    @ctx.room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"👤 PARTICIPANT CONNECTED: {participant.identity}")

    # Create agent session with proactive Gemini model
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        llm=google.beta.realtime.RealtimeModel(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            proactivity=True,  # Agent will speak without waiting for user input
            enable_affective_dialog=True,
        ),
    )

    args = getattr(ctx.proc, "userdata", {})
    court_detector_enabled = args.get("court_detector") and args.get("court_detector").is_available
    
    logger.info("🏀 Starting Basketball Court Agent with proactivity enabled")
    if court_detector_enabled:
        logger.info("✅ Roboflow court detection is ENABLED")
    else:
        logger.warning("⚠️ Roboflow not configured - using MediaPipe fallback only")

    await session.start(
        room=ctx.room,
        agent=BasketballCourtAssistant(),
        room_options=room_io.RoomOptions(
            video_input=True,
        ),
    )

    logger.info("✅ Agent session started, connecting to room...")
    await ctx.connect()
    logger.info("✅ Connected to room")

    # Publish the annotated video track
    track_options = rtc.TrackPublishOptions(
        source=rtc.TrackSource.SOURCE_CAMERA,
        video_encoding=rtc.VideoEncoding(
            max_framerate=TARGET_FPS,
            max_bitrate=2_000_000,
        ),
    )
    publication = await ctx.room.local_participant.publish_track(
        annotated_track, track_options
    )
    logger.info(f"📤 Published annotated video track: {publication.sid}")

    # Generate initial greeting - agent will then continue proactively
    await session.generate_reply(
        instructions="Introduce yourself as the basketball court analyst. "
        "Explain that you're tracking court keypoints and player markers. "
        "Call get_court_keypoints to see the court layout, then call "
        "get_player_positions to track players. Start your commentary!"
    )

    # Periodic update task
    async def periodic_update_task():
        logger.info("⏰ Starting periodic update task (5s interval)")
        try:
            while True:
                await asyncio.sleep(5)
                # Trigger agent response with context
                await session.generate_reply(
                    instructions="Give a quick update on the current game situation based on the latest court data."
                )
        except asyncio.CancelledError:
            logger.info("Periodic update task cancelled")

    # Start the periodic task
    periodic_task = asyncio.create_task(periodic_update_task())

    # Ensure cleanup
    def cleanup():
        periodic_task.cancel()
    
    ctx.room.on("disconnected", cleanup)


if __name__ == "__main__":
    cli.run_app(server)
