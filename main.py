import pygame
import time
import numpy as np
import config  
from simulation import TrafficSim

# --------------------------
# Main loop (unchanged except DQN additions)
# --------------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((config.SCREEN_W, config.SCREEN_H))
    pygame.display.set_caption("Traffic Optimization Simulator (DQN)")
    clock = pygame.time.Clock()

    sim = TrafficSim(screen)

    running = True
    last_time = time.time()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False; break
                if event.key == pygame.K_SPACE:
                    sim.paused = not sim.paused
                if event.key == pygame.K_n:
                    if sim.paused:
                        sim.single_step = True
                if event.key == pygame.K_d:
                    sim.debug = not sim.debug
                if event.key == pygame.K_t:
                    sim.training_enabled = not sim.training_enabled
                if event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                    sim.time_scale = min(sim.time_scale * 1.5, 3600.0)
                if event.key == pygame.K_MINUS or event.key == pygame.K_UNDERSCORE:
                    sim.time_scale = max(0.1, sim.time_scale / 1.5)

        rt = time.time()
        real_dt = min(1/15, rt - last_time) if last_time else 1/config.FPS
        last_time = rt

        sim.step(real_dt)
        sim.draw()
        pygame.display.flip()
        clock.tick(config.FPS)

    pygame.quit()
    print("Exiting. Final metrics:")
    avg_travel = np.mean(sim.completed_travel_times) if sim.completed_travel_times else 0.0
    print(f"Total served: {sim.total_served}, Avg travel time: {avg_travel:.1f}s")

if __name__ == "__main__":
    main()