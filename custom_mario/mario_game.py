import os
import math
import pygame
import numpy as np
from os import listdir
from os.path import join, isfile
from typing import Tuple, List, Optional
from custom_mario.physics_config import PhysicsConfig

# Standard Screen & Game Parameters
WIDTH, HEIGHT = 1056, 720
FPS = 30
PLAYER_VEL = 5
REGION_SIZE = 146

# Asset Directory Location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARIWORLD_ASSETS = os.path.abspath(join(BASE_DIR, "..", "MariorldModels", "assets"))


def flip(sprites):
    return [pygame.transform.flip(sprite, True, False) for sprite in sprites]


def load_sprite_sheets(dir1, dir2, width, height, direction=False, assets_dir=MARIWORLD_ASSETS):
    path = join(assets_dir, dir1, dir2)
    if not os.path.exists(path):
        # Fallback dummy surface if assets not found
        surf = pygame.Surface((width, height), pygame.SRCALPHA)
        return {"idle": [surf], "idle_left": [surf], "idle_right": [surf]}

    images = [f for f in listdir(path) if isfile(join(path, f))]
    all_sprites = {}

    for image in images:
        sprite_sheet = pygame.image.load(join(path, image)).convert_alpha()

        sprites = []
        for i in range(sprite_sheet.get_width() // width):
            surface = pygame.Surface((width, height), pygame.SRCALPHA, 32)
            rect = pygame.Rect(i * width, 0, width, height)
            surface.blit(sprite_sheet, (0, 0), rect)
            sprites.append(pygame.transform.scale2x(surface))

        if direction:
            all_sprites[image.replace(".png", "") + "_right"] = sprites
            all_sprites[image.replace(".png", "") + "_left"] = flip(sprites)
        else:
            all_sprites[image.replace(".png", "")] = sprites

    return all_sprites


def get_block(size, assets_dir=MARIWORLD_ASSETS):
    path = join(assets_dir, "Terrain", "Terrain.png")
    if not os.path.exists(path):
        surf = pygame.Surface((size, size))
        surf.fill((100, 100, 100))
        return surf
    image = pygame.image.load(path).convert_alpha()
    surface = pygame.Surface((size, size), pygame.SRCALPHA, 32)
    rect = pygame.Rect(96, 0, size, size)
    surface.blit(image, (0, 0), rect)
    return pygame.transform.scale2x(surface)


class Player(pygame.sprite.Sprite):
    COLOR = (255, 0, 0)
    ANIMATION_DELAY = 3

    def __init__(self, x, y, width, height, physics: Optional[PhysicsConfig] = None):
        super().__init__()
        self.rect = pygame.Rect(x, y, width, height)
        self.physics = physics if physics is not None else PhysicsConfig.default()
        self.x_vel = 0.0
        self.y_vel = 0.0
        self.mask = None
        self.direction = "left"
        self.animation_count = 0
        self.fall_count = 0
        self.jump_count = 0
        self.hit = False
        self.hit_count = 0
        self.is_jumping = False
        self.sprite_sheet = "idle"

        # Lazy load sprites
        try:
            self.SPRITES = load_sprite_sheets("MainCharacters", "MaskDude", 32, 32, True)
            self.sprite = self.SPRITES.get("idle_left", [pygame.Surface((width, height))])[0]
        except Exception:
            self.SPRITES = {}
            self.sprite = pygame.Surface((width, height))

        self.update_mask()

    def set_physics(self, physics: PhysicsConfig):
        self.physics = physics

    def update_mask(self):
        if self.sprite:
            self.mask = pygame.mask.from_surface(self.sprite)
        else:
            self.mask = pygame.mask.Mask((self.rect.width, self.rect.height), fill=True)

    def jump(self):
        self.y_vel = self.physics.jump_vel
        self.is_jumping = True
        self.animation_count = 0
        self.jump_count += 1
        if self.jump_count == 1:
            self.fall_count = 0

    def move(self, dx, dy):
        self.rect.x += dx
        self.rect.y += dy

    def make_hit(self):
        self.hit = True

    def move_left(self, vel):
        self.x_vel = max(-vel, self.x_vel - self.physics.accel)
        if self.direction != "left":
            self.direction = "left"
            self.animation_count = 0

    def move_right(self, vel):
        self.x_vel = min(vel, self.x_vel + self.physics.accel)
        if self.direction != "right":
            self.direction = "right"
            self.animation_count = 0

    def apply_friction(self):
        f = self.physics.friction
        if self.x_vel > 0:
            self.x_vel = max(0.0, self.x_vel - f)
        elif self.x_vel < 0:
            self.x_vel = min(0.0, self.x_vel + f)
        if abs(self.x_vel) < 0.1:
            self.x_vel = 0.0

    def loop(self, fps=FPS, jump_held=False):
        if self.y_vel < 0 or self.fall_count > 0:
            if self.y_vel < 0:
                current_gravity = self.physics.gravity if jump_held else self.physics.jump_cut_gravity
            else:
                current_gravity = self.physics.fall_gravity

            self.y_vel = min(self.physics.max_fall_speed, self.y_vel + current_gravity)

        self.move(self.x_vel, self.y_vel)

        if self.hit:
            self.hit_count += 1
        if self.hit_count > fps * 2:
            self.hit = False
            self.hit_count = 0

        self.fall_count += 1
        self.update_sprite()

    def landed(self):
        self.fall_count = 0
        self.y_vel = 0.0
        self.jump_count = 0
        self.is_jumping = False

    def hit_head(self):
        self.y_vel *= -1.0

    def update_sprite(self):
        self.sprite_sheet = "idle"
        if self.hit:
            self.sprite_sheet = "hit"
        elif self.y_vel < 0:
            if self.jump_count == 1:
                self.sprite_sheet = "jump"
            elif self.jump_count == 2:
                self.sprite_sheet = "double_jump"
        elif self.y_vel > self.physics.gravity * 2:
            self.sprite_sheet = "fall"
        elif self.x_vel != 0:
            self.sprite_sheet = "run"

        if self.SPRITES:
            sprite_sheet_name = self.sprite_sheet + "_" + self.direction
            sprites = self.SPRITES.get(sprite_sheet_name, self.SPRITES.get("idle_left", [self.sprite]))
            sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
            self.sprite = sprites[sprite_index]
            self.animation_count += 1
        self.update_mask()

    def draw(self, win, offset_x):
        win.blit(self.sprite, (self.rect.x - offset_x, self.rect.y))


class Object(pygame.sprite.Sprite):
    def __init__(self, x, y, width, height, name=None):
        super().__init__()
        self.rect = pygame.Rect(x, y, width, height)
        self.image = pygame.Surface((width, height), pygame.SRCALPHA)
        self.width = width
        self.height = height
        self.name = name

    def draw(self, win, offset_x):
        win.blit(self.image, (self.rect.x - offset_x, self.rect.y))


class Block(Object):
    def __init__(self, x, y, size):
        super().__init__(x, y, size, size, name="block")
        block = get_block(size)
        self.image.blit(block, (0, 0))
        self.mask = pygame.mask.from_surface(self.image)


class Fire(Object):
    ANIMATION_DELAY = 3

    def __init__(self, x, y, width, height):
        super().__init__(x, y, width, height, "fire")
        try:
            self.fire = load_sprite_sheets("Traps", "Fire", width, height)
        except Exception:
            self.fire = {"off": [self.image], "on": [self.image]}
        self.image = self.fire["off"][0]
        self.mask = pygame.mask.from_surface(self.image)
        self.animation_count = 0
        self.animation_name = "off"

    def on(self):
        self.animation_name = "on"

    def off(self):
        self.animation_name = "off"

    def loop(self):
        sprites = self.fire.get(self.animation_name, [self.image])
        sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
        self.image = sprites[sprite_index]
        self.animation_count += 1
        self.rect = self.image.get_rect(topleft=(self.rect.x, self.rect.y))
        self.mask = pygame.mask.from_surface(self.image)
        if self.animation_count // self.ANIMATION_DELAY > len(sprites):
            self.animation_count = 0


class Checkpoint(Object):
    ANIMATION_DELAY = 4

    def __init__(self, x, y, width=64, height=64):
        super().__init__(x, y, width, height, name="flag")
        self.x = x
        self.y = y
        try:
            self.flag = load_sprite_sheets(join("Items", "Checkpoints"), "Checkpoint", width, height)
        except Exception:
            self.flag = {"idle": [self.image]}
        self.image = self.flag.get("idle", [self.image])[0]
        self.mask = pygame.mask.from_surface(self.image)
        self.animation_count = 0
        self.animation_name = "idle"

    def loop(self):
        sprites = self.flag.get(self.animation_name, [self.image])
        sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
        self.image = sprites[sprite_index]
        self.animation_count += 1
        self.rect = self.image.get_rect(topleft=(self.rect.x, self.rect.y))
        self.mask = pygame.mask.from_surface(self.image)
        if self.animation_count // self.ANIMATION_DELAY > len(sprites):
            self.animation_count = 0


class Spikes(Object):
    def __init__(self, x, y, width, height):
        super().__init__(x, y, width, height, "spikes")
        try:
            self.spikes = load_sprite_sheets("Traps", "Spikes", width, height)
            self.image = self.spikes.get("Idle", [self.image])[0]
        except Exception:
            pass
        self.mask = pygame.mask.from_surface(self.image)


class Flying_enemy(Object):
    ANIMATION_DELAY = 4

    def __init__(self, x, y, width, height):
        super().__init__(x, y, width, height, "flying_box")
        try:
            self.flying_box = load_sprite_sheets("Traps", "flying_enemy", width, height)
        except Exception:
            self.flying_box = {"Idle": [self.image], "Fly": [self.image], "Attack": [self.image], "Hit": [self.image]}
        self.image = self.flying_box.get("Idle", [self.image])[0]
        self.mask = pygame.mask.from_surface(self.image)
        self.animation_count = 0
        self.animation_name = "Idle"

    def fly(self):
        self.animation_name = "Fly"

    def attack(self):
        self.animation_name = "Attack"

    def hit(self):
        self.animation_name = "Hit"

    def loop(self):
        sprites = self.flying_box.get(self.animation_name, [self.image])
        sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
        self.image = sprites[sprite_index]
        self.animation_count += 1
        self.rect = self.image.get_rect(topleft=(self.rect.x, self.rect.y))
        self.mask = pygame.mask.from_surface(self.image)
        if self.animation_count // self.ANIMATION_DELAY == len(sprites) // 2:
            self.attack()
        if self.animation_count // self.ANIMATION_DELAY > len(sprites):
            self.animation_count = 0


class Green_enemy(Object):
    ANIMATION_DELAY = 4
    THRESHOLD = 100

    def __init__(self, x, y, width, height):
        super().__init__(x, y, width, height, "green_enemy")
        self.x = x
        self.y = y
        self.x_vel = 0
        self.steps = 0
        try:
            self.green_enemy = load_sprite_sheets("Traps", "green_enemy", width, height, direction=True)
            self.image = self.green_enemy.get("Idle_left", [self.image])[0]
        except Exception:
            self.green_enemy = {}
        self.mask = pygame.mask.from_surface(self.image)
        self.rect = pygame.Rect(self.x, self.y, self.width, self.height)
        self.animation_count = 0
        self.direction = "left"
        self.animation_name = "Idle"
        self.hit = False
        self.hit_count = 0
        self.alive = True

    def move(self, dx):
        self.rect.x += dx

    def make_hit(self):
        self.hit = True

    def move_left(self, vel):
        self.x_vel = -vel
        if self.direction != "right":
            self.direction = "right"
            self.animation_count = 0

    def move_right(self, vel):
        self.x_vel = vel
        if self.direction != "left":
            self.direction = "left"
            self.animation_count = 0

    def loop(self, fps=FPS):
        self.move(self.x_vel)
        if self.hit:
            self.hit_count += 1
        if self.hit_count > 10:
            self.hit = False
            self.hit_count = 0
        self.update_sprite()

    def update_sprite(self):
        if self.hit:
            self.animation_name = "Hit"

        if self.green_enemy:
            sprite_name = self.animation_name + "_" + self.direction
            sprites = self.green_enemy.get(sprite_name, [self.image])
            sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
            self.image = sprites[sprite_index]
            self.animation_count += 1
            self.steps += 1
            self.rect = self.image.get_rect(topleft=(self.rect.x, self.rect.y))
            self.mask = pygame.mask.from_surface(self.image)
            if self.animation_count // self.ANIMATION_DELAY > len(sprites):
                self.animation_count = 0

    def run(self):
        self.animation_name = "Run"
        self.x_vel = 3

    def run_attack(self):
        self.animation_name = "Run_Attack"

    def movement(self, player):
        if self.x_vel == 0:
            self.run()

        if player.rect.x <= self.rect.x + self.THRESHOLD:
            self.run_attack()

        if 0 <= self.steps % (self.ANIMATION_DELAY * 40) <= self.ANIMATION_DELAY * 20:
            self.move_left(PLAYER_VEL)
        else:
            self.move_right(PLAYER_VEL)

    def destroy(self):
        self.alive = False
        self.kill()


def handle_vertical_collision(player, objects, dy):
    collided_objects = []
    for obj in objects:
        if pygame.sprite.collide_mask(player, obj):
            if dy > 0:
                if obj.name == "flying_box":
                    if player.rect.bottom >= HEIGHT - 100:
                        player.hit_head()
                        continue
                elif obj.name == "green_enemy":
                    obj.destroy()
                player.rect.bottom = obj.rect.top
                player.landed()
            elif dy < 0 and obj.rect.top < player.rect.top:
                player.rect.top = obj.rect.bottom
                player.hit_head()
                if obj.name == "flying_box":
                    player.make_hit()

            collided_objects.append(obj)

    return collided_objects


def collide(player, objects, dx):
    player.move(dx, 0)
    player.update_mask()
    collided_object = None
    for obj in objects:
        if pygame.sprite.collide_mask(player, obj):
            if obj.name in ["green_enemy", "fire", "spikes"]:
                player.make_hit()
            else:
                if obj.name == "flying_box":
                    continue
                if obj.rect.top >= player.rect.bottom - 6:
                    continue
                collided_object = obj
                break

    player.move(-dx, 0)
    player.update_mask()
    return collided_object


def apply_action(player, objects, action: int):
    """
    Action Mapping:
    0: Idle
    1: Move Left
    2: Move Right
    3: Jump
    4: Move Right + Jump
    5: Move Left + Jump
    """
    collide_left = collide(player, objects, -PLAYER_VEL * 2)
    collide_right = collide(player, objects, PLAYER_VEL * 2)

    moving = False
    jump_held = False

    if action == 1 and not collide_left:  # Left
        player.move_left(PLAYER_VEL)
        moving = True
    elif action == 2 and not collide_right:  # Right
        player.move_right(PLAYER_VEL)
        moving = True
    elif action == 3 and player.jump_count < 2:  # Jump
        if player.jump_count == 0:
            player.jump()
        jump_held = True
    elif action == 4 and not collide_right and player.jump_count < 2:  # Right + Jump
        if player.jump_count == 0:
            player.jump()
        player.move_right(PLAYER_VEL)
        moving = True
        jump_held = True
    elif action == 5 and not collide_left and player.jump_count < 2:  # Left + Jump
        if player.jump_count == 0:
            player.jump()
        player.move_left(PLAYER_VEL)
        moving = True
        jump_held = True

    if not moving:
        player.apply_friction()

    if player.x_vel < 0 and collide_left:
        player.x_vel = 0
    elif player.x_vel > 0 and collide_right:
        player.x_vel = 0

    player.loop(FPS, jump_held=jump_held)

    vertical_collide = handle_vertical_collision(player, objects, player.y_vel)
    for obj in vertical_collide:
        if obj and obj.name in ["fire", "spikes"]:
            player.make_hit()
        if obj and obj.name == "flying_box":
            if player.rect.bottom >= obj.rect.top:
                obj.hit()
            else:
                player.make_hit()
        if obj and obj.name == "green_enemy":
            obj.make_hit()
