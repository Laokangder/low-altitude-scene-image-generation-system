"""
Prompt Templates for Low-Altitude Maritime Rescue Scene Generation
海域搜救场景提示词模板库
"""

# ======================
# Weather Conditions (天气)
# ======================
WEATHER_OPTIONS = [
    "clear sky",           # 晴朗
    "sunny",             # 阳光明媚
    "partly cloudy",     # 多云
    "overcast",         # 阴天
    "stormy",           # 暴风雨
    "heavy rain",        # 大雨
    "light rain",       # 小雨
    "foggy",            # 有雾
    "sea fog",          # 海雾
    "hazy",             # 烟雾弥漫
    "thunderstorm",      # 雷暴
    "windy",            # 起风
]

# ======================
# Time of Day (时间)
# ======================
TIME_OPTIONS = [
    "dawn",              # 清晨
    "early morning",    # 早晨
    "morning",         # 上午
    "noon",             # 正午
    "afternoon",        # 下午
    "sunset",           # 黄昏
    "dusk",             # 傍晚
    "night",            # 夜晚
    "midnight",         # 午夜
]

# ======================
# Rescue Subjects (主体)
# ======================
SUBJECT_OPTIONS = [
    # 落水人员
    "person wearing orange life jacket floating in water",
    "person wearing red life vest struggling in waves",
    "distressed swimmer clinging to debris",
    "unconscious person face down in water",
    "person waving for help on life raft",
    "group of survivors on small raft",
    "solitary figure in distress",
    # 救生设备
    "overturned small boat",
    "capsized fishing vessel",
    "damaged sailboat",
    "floating red lifebuoy",
    "orange life ring with rope",
    "emergency life raft",
    "abandoned life jacket",
    # 搜救设备
    "rescue drone hovering above",
    "search and rescue helicopter",
    "coast guard vessel",
    "rescue boat with searchlight",
    "lifeguard on jet ski",
    # 其他目标
    "floating cargo container",
    "oil spill spread on water",
    "debris field after storm",
    "missing vessel wreckage",
]

# ======================
# Camera Angles (低空专属视角)
# ======================
CAMERA_ANGLE_OPTIONS = [
    "top-down drone view from directly above",
    "aerial top-down perspective",
    "45-degree aerial shot from drone",
    "slight oblique angle from low altitude",
    "bird's eye view from low-flying drone",
    "high angle shot from 100m altitude",
    "nadir view from drone camera",
    "low altitude aerial perspective",
    "overhead drone view at 50m",
    "diagonal aerial view from 80m",
]

# ======================
# Water & Wave Conditions
# ======================
WATER_CONDITIONS = [
    "choppy waves",
    "calm sea",
    "rough seas",
    "moderate waves",
    "whitecaps on water",
    "breaking waves",
    "swelling ocean",
    "calm waters",
    "turbulent water",
    "rip currents visible",
]

# ======================
# Additional Scene Elements
# ======================
SCENE_ELEMENTS = [
    "searchlight beams",
    "rescue signals",
    "flashing strobe lights",
    "smoke signals",
    " SOS marking on ground",
    "distress flares",
    "vessel navigation lights",
    "coast guard boats in distance",
    "nearby cliffs",
    "horizon line",
    "distant coastline",
    "sea birds flying",
]

# ======================
# Base Positive Prompts (通用正向)
# ======================
BASE_POSITIVE = [
    "highres",
    "photorealistic",
    "8k resolution",
    "highly detailed",
    "professional photography",
    "cinematic lighting",
    "sharp focus",
    "detailed textures",
    "realistic water reflections",
    "accurate shadows",
    "masterpiece",
    "best quality",
]

# ======================
# Base Negative Prompts (通用反向)
# ======================
BASE_NEGATIVE = [
    "worst quality",
    "low quality",
    "distorted perspective",
    "deformed",
    "cartoon",
    "anime",
    "abstract",
    "blur",
    "blurry",
    "out of focus",
    "amateur",
    "overexposed",
    "underexposed",
    "noise",
    " artifact",
    "watermark",
    "text",
    "signature",
    "cropped",
    "frame",
]

# ======================
# Scene Template Dictionary
# ======================
SCENE_TEMPLATES = {
    "weather": WEATHER_OPTIONS,
    "time_of_day": TIME_OPTIONS,
    "subject": SUBJECT_OPTIONS,
    "camera_angle": CAMERA_ANGLE_OPTIONS,
    "water_condition": WATER_CONDITIONS,
    "scene_elements": SCENE_ELEMENTS,
}

# ======================
# Metadata Keys
# ======================
METADATA_KEYS = [
    "weather",
    "time_of_day",
    "subject",
    "camera_angle",
    "water_condition",
    "scene_elements",
]