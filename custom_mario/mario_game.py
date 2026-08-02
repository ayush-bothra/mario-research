import os
import pygame
from os import listdir
from os.path import join, isfile
from typing import List, Optional, Dict
from custom_mario.physics_config import PhysicsConfig

# Standard Screen & Game Parameters
WIDTH, HEIGHT = 1056, 720
FPS = 30
PLAYER_VEL = 5
REGION_SIZE = 146
HAZARDS = {"fire", "spikes", "green_enemy"}

# Asset Directory Location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARIWORLD_ASSETS = os.path.abspath(join(BASE_DIR, "..", "MariorldModels", "assets"))


def flip(sprites: List[pygame.Surface]) -> List[pygame.Surface]:
    return [pygame.transform.flip(sprite, True, False) for sprite in sprites]


def load_sprite_sheets(
    dir1: str,
    dir2: str,
    width: int,
    height: int,
    direction: bool = False,
    assets_dir: str = MARIWORLD_ASSETS,
) -> Dict[str, List[pygame.Surface]]:
    path = join(assets_dir, dir1, dir2)

    if not os.path.exists(path):
        surf = pygame.Surface((width * 2, height * 2), pygame.SRCALPHA)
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

        base_name = image.replace(".png", "")
        if direction:
            all_sprites[base_name + "_right"] = sprites
            all_sprites[base_name + "_left"] = flip(sprites)
        else:
            all_sprites[base_name] = sprites

    return all_sprites


def get_block(size: int, assets_dir: str = MARIWORLD_ASSETS) -> pygame.Surface:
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


class BaseEntity(pygame.sprite.Sprite):
    """Base class for all drawn game objects."""

    def __init__(
        self, x: int, y: int, width: int, height: int, name: Optional[str] = None
    ):
        super().__init__()
        self.rect = pygame.Rect(x, y, width, height)
        self.image = pygame.Surface((width, height), pygame.SRCALPHA)
        self.mask = None
        self.width = width
        self.height = height
        self.name = name

    def destroy(self):
        pass

    def make_hit(self):
        pass

    def trigger_hit(self):
        pass

    def update_mask(self):
        if self.image:
            self.mask = pygame.mask.from_surface(self.image)

    def draw(self, win: pygame.Surface, offset_x: int):
        win.blit(self.image, (self.rect.x - offset_x, self.rect.y))


class AnimatedObject(BaseEntity):
    """Base class that encapsulates frame looping and surface mask updates."""

    ANIMATION_DELAY = 4

    def __init__(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        sprite_dict: Dict[str, List[pygame.Surface]],
        name: Optional[str] = None,
    ):
        super().__init__(x, y, width, height, name=name)
        self.sprites = sprite_dict or {}
        self.animation_name = "idle"
        self.animation_count = 0
        self.update_mask()

    def update_animation(self):
        sprites = self.sprites.get(self.animation_name, [self.image])
        if not sprites:
            return

        sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
        self.image = sprites[sprite_index]
        self.animation_count += 1

        self.rect = self.image.get_rect(topleft=(self.rect.x, self.rect.y))
        self.update_mask()

        if self.animation_count // self.ANIMATION_DELAY >= len(sprites):
            self.animation_count = 0


class Player(BaseEntity):
    COLOR = (255, 0, 0)
    ANIMATION_DELAY = 3

    def __init__(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        physics: Optional[PhysicsConfig] = None,
    ):
        super().__init__(x, y, width, height, name="player")
        self.physics = physics if physics is not None else PhysicsConfig.default()
        self.x_vel = 0.0
        self.y_vel = 0.0
        self.direction = "left"
        self.animation_count = 0
        self.fall_count = 0
        self.jump_count = 0
        self.hit = False
        self.hit_count = 0
        self.is_jumping = False
        self.sprite_sheet = "idle"
        self.max_jumps = 2
        self.jumps_left = self.max_jumps
        self.jump_key_pressed = False

        self.SPRITES = load_sprite_sheets(
            "MainCharacters", "MaskDude", 32, 32, direction=True
        )
        # Default to idle_left
        self.image = self.SPRITES.get("idle_left", [pygame.Surface((width, height))])[0]
        self.update_mask()

    def set_physics(self, physics: PhysicsConfig):
        self.physics = physics

    def handle_jump(self, jump_requested: bool):
        """
        Handles jump input with edge detection to support double jumping.
        """
        # Trigger only on initial key press edge (not while holding continuously)
        if jump_requested and not self.jump_key_pressed:
            if self.fall_count <= 3 or self.jumps_left > 0:
                self.jump()

        self.jump_key_pressed = jump_requested

    def jump(self):
        if self.fall_count <= 3:
            # First jump from ground
            self.y_vel = self.physics.jump_vel
            self.is_jumping = True
            self.jump_count = 1
            self.jumps_left = self.max_jumps - 1
            self.animation_count = 0
        elif self.jumps_left > 0:
            # Mid-air double jump
            self.y_vel = self.physics.jump_vel
            self.is_jumping = True
            self.jump_count += 1
            self.jumps_left -= 1
            self.animation_count = 0

    def move(self, dx: float, dy: float):
        self.rect.x += int(dx)
        self.rect.y += int(dy)

    def make_hit(self):
        self.hit = True

    def move_left(self, vel: float):
        self.x_vel = max(-vel, self.x_vel - self.physics.accel)
        if self.direction != "left":
            self.direction = "left"
            self.animation_count = 0

    def move_right(self, vel: float):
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

        # Clean threshold to prevent floating-point vibration
        if abs(self.x_vel) < 0.2:
            self.x_vel = 0.0

    def loop(self, fps: int = FPS, jump_held: bool = False):
        if self.y_vel < 0 or self.fall_count > 0:
            if self.y_vel < 0:
                current_gravity = (
                    self.physics.gravity if jump_held else self.physics.jump_cut_gravity
                )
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
        self.jumps_left = self.max_jumps
        self.is_jumping = False

    def hit_head(self):
        self.y_vel *= -1.0

    def update_sprite(self):
        # 1. Determine target state
        target_state = "idle"
        if self.hit:
            target_state = "hit"
        elif self.y_vel < 0:
            target_state = "jump" if self.jump_count <= 1 else "double_jump"
        elif (
            self.fall_count > 3
        ):  # Hysteresis: only trigger fall if ungrounded for >3 frames
            target_state = "fall"
        elif abs(self.x_vel) > 0.2:  # Explicit deadzone check
            target_state = "run"

        # 2. Reset animation counter if state changed
        if target_state != self.sprite_sheet:
            self.sprite_sheet = target_state
            self.animation_count = 0

        # 3. Retrieve sprites safely
        sprite_sheet_name = f"{self.sprite_sheet}_{self.direction}"
        sprites = self.SPRITES.get(
            sprite_sheet_name, self.SPRITES.get(f"idle_{self.direction}", [self.image])
        )

        # 4. Advance frame index
        sprite_index = (self.animation_count // self.ANIMATION_DELAY) % len(sprites)
        self.image = sprites[sprite_index]
        self.animation_count += 1
        self.update_mask()


class Block(BaseEntity):
    def __init__(self, x: int, y: int, size: int):
        super().__init__(x, y, size, size, name="block")
        self.image = get_block(size)
        self.update_mask()


class Fire(AnimatedObject):
    def __init__(self, x: float | int, y: float | int, width: int, height: int):
        sprites = load_sprite_sheets("Traps", "Fire", width, height)
        self.pos_x: float = float(x)
        self.pos_y: float = float(y)
        super().__init__(
            round(self.pos_x),
            round(self.pos_y),
            width,
            height,
            sprite_dict=sprites,
            name="fire",
        )
        self.animation_name = "off"

    def on(self):
        self.animation_name = "on"

    def off(self):
        self.animation_name = "off"

    def loop(self):
        self.update_animation()


class Checkpoint(AnimatedObject):
    def __init__(self, x: int, y: int, width: int = 64, height: int = 64):
        sprites = load_sprite_sheets(
            join("Items", "Checkpoints"), "Checkpoint", width, height
        )
        super().__init__(x, y, width, height, sprite_dict=sprites, name="flag")
        self.animation_name = "idle"
        self.x = x
        self.y = y

    def loop(self):
        self.update_animation()


class Spikes(BaseEntity):
    def __init__(self, x: int, y: int, width: int, height: int):
        super().__init__(x, y, width, height, name="spikes")
        spikes_dict = load_sprite_sheets("Traps", "Spikes", width, height)
        self.image = spikes_dict.get("Idle", [self.image])[0]
        self.update_mask()


class Flying_enemy(AnimatedObject):
    def __init__(self, x: float | int, y: float | int, width: int, height: int):
        sprites = load_sprite_sheets("Traps", "flying_enemy", width, height)
        self.pos_x: float = float(x)
        self.pos_y: float = float(y)
        super().__init__(
            round(self.pos_x),
            round(self.pos_y),
            width,
            height,
            sprite_dict=sprites,
            name="flying_box",
        )
        self.animation_name = "Idle"

    def fly(self):
        self.animation_name = "Fly"

    def attack(self):
        self.animation_name = "Attack"

    def trigger_hit(self):
        self.animation_name = "Hit"

    def loop(self):
        sprites = self.sprites.get(self.animation_name, [self.image])
        if self.animation_count // self.ANIMATION_DELAY == len(sprites) // 2:
            self.attack()
        self.update_animation()


class Green_enemy(AnimatedObject):
    THRESHOLD = 100

    def __init__(self, x: int, y: int, width: int, height: int):
        sprites = load_sprite_sheets(
            "Traps", "green_enemy", width, height, direction=True
        )
        super().__init__(x, y, width, height, sprite_dict=sprites, name="green_enemy")
        self.pos_x = float(x)
        self.pos_y = float(y)
        self.x_vel = 0
        self.steps = 0
        self.direction = "left"
        self.state = "Idle"
        self.hit = False
        self.hit_count = 0
        self.is_alive = True

    def move_left(self, vel: float):
        self.x_vel = -vel
        self.direction = "right"

    def move_right(self, vel: float):
        self.x_vel = vel
        self.direction = "left"

    def movement(self, player: Player):
        if self.x_vel == 0:
            self.state = "Run"
            self.x_vel = 3

        if player.rect.x <= self.rect.x + self.THRESHOLD:
            self.state = "Run_Attack"

        if 0 <= self.steps % (self.ANIMATION_DELAY * 40) <= self.ANIMATION_DELAY * 20:
            self.move_left(PLAYER_VEL)
        else:
            self.move_right(PLAYER_VEL)

    def loop(self, fps: int = FPS):
        self.pos_x += self.x_vel
        self.steps += 1
        self.rect.x = int(self.pos_x)
        if self.hit:
            self.hit_count += 1
            self.state = "Hit"
            if self.hit_count > 10:
                self.hit = False
                self.hit_count = 0

        self.animation_name = f"{self.state}_{self.direction}"
        self.update_animation()

    def make_hit(self):
        self.hit = True

    def destroy(self):
        self.is_alive = False
        self.kill()


# --- TOP LEVEL COLLISION & ACTION UTILITIES ---


def handle_vertical_collision(
    player: Player, objects: List[BaseEntity], dy: float
) -> List[BaseEntity]:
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


def collide(
    player: Player, objects: List[BaseEntity], dx: float
) -> Optional[BaseEntity]:
    player.move(dx, 0)
    player.update_mask()
    collided_object = None

    for obj in objects:
        if pygame.sprite.collide_mask(player, obj):
            if obj.name in HAZARDS:
                player.make_hit()
            else:
                if obj.name == "flying_box" or obj.rect.top >= player.rect.bottom - 6:
                    continue
                collided_object = obj
                break

    player.move(-dx, 0)
    player.update_mask()
    return collided_object


def apply_action(player: Player, objects: List[BaseEntity], action: int):
    ACTIONS = {
        0: (0, False),
        1: (-1, False),
        2: (1, False),
        3: (0, True),
        4: (1, True),
        5: (-1, True),
    }

    dx_dir, want_jump = ACTIONS.get(action, (0, False))

    collide_left = collide(player, objects, -PLAYER_VEL * 2)
    collide_right = collide(player, objects, PLAYER_VEL * 2)

    moving = False

    if dx_dir == -1 and not collide_left:
        player.move_left(PLAYER_VEL)
        moving = True
    elif dx_dir == 1 and not collide_right:
        player.move_right(PLAYER_VEL)
        moving = True

    player.handle_jump(want_jump)

    if not moving:
        player.apply_friction()

    if player.x_vel < 0 and collide_left:
        player.x_vel = 0.0
    elif player.x_vel > 0 and collide_right:
        player.x_vel = 0.0

    player.loop(FPS, jump_held=want_jump)

    vertical_collide = handle_vertical_collision(player, objects, player.y_vel)
    for obj in vertical_collide:
        if obj and obj.name in {"fire", "spikes"}:
            player.make_hit()
        elif obj and obj.name == "flying_box":
            if player.rect.bottom >= obj.rect.top:
                obj.trigger_hit()
            else:
                player.make_hit()
        elif obj and obj.name == "green_enemy":
            obj.make_hit()
