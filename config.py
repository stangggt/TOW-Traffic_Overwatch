# --------------------------
# CONFIG
# --------------------------
SCREEN_W, SCREEN_H = 1200, 800
FPS = 60
SIM_TARGET_FPS = 60  # target update freq
TIME_SCALE = 30.0    # simulated seconds per real second (adjustable). Default 60 => 1 sim-minute per real second
MAX_VEHICLES = 600   # goal support up to hundreds
SPAWN_EDGE_BUFFER = 30  # px from screen border for spawns
VEHICLE_LENGTH = 14
VEHICLE_WIDTH = 8
MOTO_LENGTH = 10
MOTO_WIDTH = 5

# Speeds: 45 km/h => 12.5 m/s. We'll map pixels to meters via PIXELS_PER_METER.
PIXELS_PER_METER = 2.5  # scale for visual distances (tweakable)
MEAN_SPEED_MPS = 45 * (1000/3600)  # 45 km/h in m/s ≈ 12.5 m/s
MEAN_SPEED_PPS = MEAN_SPEED_MPS * PIXELS_PER_METER  # pixels per second

# rush hour schedule in minutes of day (0-1440)
# spawn multipliers baseline 1.0 with peaks at times
RUSH_PROFILE = {
    7*60 + 50: 3.0,   # 07:50 morning rush
    12*60 + 0: 1.8,   # 12:00 lunch
    16*60 + 30: 3.2   # 16:30 afternoon
}

BASE_SPAWN_RATE = 0.12  # vehicles per second baseline per spawn point (urban-near-university)
MOTO_SHARE = 0.35       # proportion of motorcycles among vehicles

# PHASE and discretization (kept from original)
PHASE_DURATION = 15.0   # seconds of simulated time for each action/phase
STATE_BUCKETS = [0, 3, 6, 10, 1000]  # kept for discretizing display only

# Actions:
ACTION_SIZE = 4  
# 0 = passing green, coming red  
# 1 = passing red, coming green  
# 2 = both red (all stop)  
# 3 = both green (free flow)

TURN_TYPE = ['straight', 'left', 'right']

# Colors
COLOR_BG = (20, 20, 30)
COLOR_ROAD = (40, 40, 40)
COLOR_CAR = (200, 60, 60)
COLOR_MOTO = (255, 200, 80)
COLOR_TEXT = (230, 230, 230)
COLOR_DEBUG = (100, 255, 100)
COLOR_GREEN = (90, 200, 120)
COLOR_RED = (220, 80, 80)

# --------------------------
# Helper utilities
# --------------------------
def clamp(x, a, b): return max(a, min(b, x))

def discretize_queue(q):
    # Return bucket index for queue length q (used only for debug display)
    for i, bound in enumerate(STATE_BUCKETS):
        if q <= bound:
            return i
    return len(STATE_BUCKETS) - 1

# --------------------------
# Map, roads, intersections (unchanged)
# --------------------------
INTERSECTIONS = [
    {'id': 0, 'pos': (300, 250)},
    {'id': 1, 'pos': (900, 250)},
    {'id': 2, 'pos': (300, 550)},
    {'id': 3, 'pos': (900, 550)},
]

ROADS = [
    (0, 250, 1200, 250, 2),
    (0, 550, 1200, 550, 2),
    (300, 0, 300, 800, 2),
    (900, 0, 900, 800, 2),
]

LANE_OFFSET = 10  # px lateral offset between lanes

SPAWN_POINTS = []

for base in [
    # The `base` list contains dictionaries with the following keys:
    {'pos': (-SPAWN_EDGE_BUFFER, 250), 'dir': (1, 0), 'group': 1},
    {'pos': (300, -SPAWN_EDGE_BUFFER), 'dir': (0, 1), 'group': 0},
    {'pos': (-SPAWN_EDGE_BUFFER, 550), 'dir': (1, 0), 'group': 1},
    {'pos': (900, 800+SPAWN_EDGE_BUFFER), 'dir': (0, -1), 'group': 0},
    # 'group': Integer representing the traffic group (e.g., 0 or 1).
]:
    
    x, y = base['pos']
    dx, dy = base['dir']
    # 'pos': Tuple representing the spawn position (x, y) in pixels.
    # 'dir': Tuple representing the direction vector (dx, dy) for vehicle movement. 
    # lane 1
    SPAWN_POINTS.append({'pos': (x + dy*LANE_OFFSET, y - dx*LANE_OFFSET), 'dir': base['dir'], 'group': base['group'], 'lane': 0})
    # lane 2
    SPAWN_POINTS.append({'pos': (x - dy*LANE_OFFSET, y + dx*LANE_OFFSET), 'dir': base['dir'], 'group': base['group'], 'lane': 1})

def build_default_routes(): #default routes for spawn points (unchanged)
    routes = []
    for s in SPAWN_POINTS:
        x, y = s['pos']
        dx, dy = s['dir']
        checkpoints = []
        if dx != 0:
            checkpoints.append((600, y))
            end_x = SCREEN_W + SPAWN_EDGE_BUFFER if dx > 0 else -SPAWN_EDGE_BUFFER
            checkpoints.append((end_x, y))
        else:
            checkpoints.append((x, 400))
            end_y = SCREEN_H + SPAWN_EDGE_BUFFER if dy > 0 else -SPAWN_EDGE_BUFFER
            checkpoints.append((x, end_y))
        routes.append(checkpoints)
    return routes

def update_target(self):
        if not self.route:
            self.current_target = None
            return
        self.current_target = self.route[0]
          

ROUTES = build_default_routes()

