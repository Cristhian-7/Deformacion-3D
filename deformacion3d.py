"""
3D Mass-Spring-Damper Grid with Interaction & Simple Cutting
Python + PyOpenGL + Pygame
"""

import sys, math
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# ------------------ Simulation params ------------------
GRID_N = 8
SPACING = 0.6
MASS = 0.5
K = 30.0
C = 1.5
DT = 0.012
GRAVITY = np.array([0.0, 0.0, 0.0], dtype=float)

# Interaction params
INTERACTION_FORCE = 80.0
INTERACTION_RADIUS = 0.8
CUT_RADIUS = 0.3   # radio de corte

# Rendering params
POINT_SIZE = 6.0
LINE_WIDTH = 1.0

# ------------------ Create grid ------------------
def make_grid(n, spacing):
    offset = (n - 1) * spacing * 0.5
    coords = np.zeros((n, n, n, 3), dtype=float)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                coords[i, j, k, 0] = (i * spacing) - offset
                coords[i, j, k, 1] = (j * spacing) - offset
                coords[i, j, k, 2] = (k * spacing) - offset
    velocities = np.zeros_like(coords)
    return coords, velocities

positions, velocities = make_grid(GRID_N, SPACING)
rest_length = SPACING

paused = False
k_spring = K
c_damp = C
interaction_radius = INTERACTION_RADIUS
interaction_force = INTERACTION_FORCE

fixed = np.zeros((GRID_N, GRID_N, GRID_N), dtype=bool)

# Lista de resortes activos (pares de nodos)
springs = []
def init_springs():
    global springs
    springs = []
    for i in range(GRID_N):
        for j in range(GRID_N):
            for k in range(GRID_N):
                for di,dj,dk in [(1,0,0),(0,1,0),(0,0,1)]:
                    ni, nj, nk = i+di, j+dj, k+dk
                    if 0 <= ni < GRID_N and 0 <= nj < GRID_N and 0 <= nk < GRID_N:
                        springs.append(((i,j,k),(ni,nj,nk)))
init_springs()

# ------------------ Physics update ------------------
def step_sim(dt):
    global positions, velocities
    forces = np.zeros_like(positions)
    for (a,b) in springs:
        i,j,k = a
        ni,nj,nk = b
        pa = positions[i,j,k]
        pb = positions[ni,nj,nk]
        diff = pb - pa
        dist = np.linalg.norm(diff)
        if dist > 1e-8:
            dir = diff/dist
            f = k_spring * (dist - rest_length) * dir
            forces[i,j,k] += f
            forces[ni,nj,nk] -= f
    # damping + gravity
    forces += -c_damp * velocities
    forces += MASS * GRAVITY
    # integrate
    for i in range(GRID_N):
        for j in range(GRID_N):
            for k in range(GRID_N):
                if fixed[i,j,k]: 
                    velocities[i,j,k] = 0
                    continue
                acc = forces[i,j,k] / MASS
                velocities[i,j,k] += acc*dt
                positions[i,j,k] += velocities[i,j,k]*dt

# ------------------ Ray utils ------------------
def screen_ray_to_world(win_x, win_y, width, height):
    model = glGetDoublev(GL_MODELVIEW_MATRIX)
    proj = glGetDoublev(GL_PROJECTION_MATRIX)
    viewport = glGetIntegerv(GL_VIEWPORT)
    real_y = viewport[3] - win_y
    near = gluUnProject(win_x, real_y, 0.0, model, proj, viewport)
    far  = gluUnProject(win_x, real_y, 1.0, model, proj, viewport)
    near = np.array(near); far = np.array(far)
    dir = far - near
    dir /= np.linalg.norm(dir)
    return near, dir

# ------------------ Interaction ------------------
def apply_interaction(mouse_x, mouse_y, width, height, force_mag, radius):
    origin, dir = screen_ray_to_world(mouse_x, mouse_y, width, height)
    n = GRID_N
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if fixed[i,j,k]: continue
                pos = positions[i,j,k]
                v = pos - origin
                t = np.dot(v, dir)
                if t < 0: continue
                closest = origin + dir*t
                dist = np.linalg.norm(pos-closest)
                if dist <= radius:
                    factor = (1.0 - dist/radius)
                    velocities[i,j,k] += dir * (force_mag*factor/MASS)*DT

def apply_cut(mouse_x, mouse_y, width, height, radius):
    global springs
    origin, dir = screen_ray_to_world(mouse_x, mouse_y, width, height)
    new_springs = []
    for (a,b) in springs:
        pa = positions[a]
        pb = positions[b]
        mid = 0.5*(pa+pb)
        v = mid - origin
        t = np.dot(v, dir)
        if t < 0: 
            new_springs.append((a,b))
            continue
        closest = origin + dir*t
        dist = np.linalg.norm(mid-closest)
        if dist > radius:
            new_springs.append((a,b))
    springs = new_springs
    print("Springs left:", len(springs))

# ------------------ Normals ------------------
def compute_vertex_normals():
    n = GRID_N
    normals = np.zeros_like(positions)
    def add_normal(i1,j1,k1, i2,j2,k2, i3,j3,k3):
        v1 = positions[i1,j1,k1]
        v2 = positions[i2,j2,k2]
        v3 = positions[i3,j3,k3]
        nrm = np.cross(v2-v1, v3-v1)
        norm = np.linalg.norm(nrm)
        if norm>1e-8:
            nrm /= norm
            normals[i1,j1,k1]+=nrm
            normals[i2,j2,k2]+=nrm
            normals[i3,j3,k3]+=nrm
    for i in range(GRID_N-1):
        for j in range(GRID_N-1):
            add_normal(0,i,j, 0,i+1,j, 0,i+1,j+1)
            add_normal(0,i,j, 0,i+1,j+1, 0,i,j+1)
            add_normal(GRID_N-1,i,j, GRID_N-1,i+1,j, GRID_N-1,i+1,j+1)
            add_normal(GRID_N-1,i,j, GRID_N-1,i+1,j+1, GRID_N-1,i,j+1)
            add_normal(i,0,j, i+1,0,j, i+1,0,j+1)
            add_normal(i,0,j, i+1,0,j+1, i,0,j+1)
            add_normal(i,GRID_N-1,j, i+1,GRID_N-1,j, i+1,GRID_N-1,j+1)
            add_normal(i,GRID_N-1,j, i+1,GRID_N-1,j+1, i,GRID_N-1,j+1)
            add_normal(i,j,0, i+1,j,0, i+1,j+1,0)
            add_normal(i,j,0, i+1,j+1,0, i,j+1,0)
            add_normal(i,j,GRID_N-1, i+1,j,GRID_N-1, i+1,j+1,GRID_N-1)
            add_normal(i,j,GRID_N-1, i+1,j+1,GRID_N-1, i,j+1,GRID_N-1)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                norm = np.linalg.norm(normals[i,j,k])
                if norm>1e-8:
                    normals[i,j,k]/=norm
    return normals

# ------------------ Draw surface ------------------
def draw_surface():
    normals = compute_vertex_normals()
    n = GRID_N
    glEnable(GL_LIGHTING); glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, [5,10,15,1])
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [1,1,1,1])
    glColor3f(0.6,0.7,1.0)
    for face in ["x0","xN","y0","yN","z0","zN"]:
        glBegin(GL_TRIANGLES)
        for i in range(n-1):
            for j in range(n-1):
                if face=="x0":
                    v1=(0,i,j); v2=(0,i+1,j); v3=(0,i+1,j+1); v4=(0,i,j+1)
                elif face=="xN":
                    v1=(n-1,i,j); v2=(n-1,i+1,j); v3=(n-1,i+1,j+1); v4=(n-1,i,j+1)
                elif face=="y0":
                    v1=(i,0,j); v2=(i+1,0,j); v3=(i+1,0,j+1); v4=(i,0,j+1)
                elif face=="yN":
                    v1=(i,n-1,j); v2=(i+1,n-1,j); v3=(i+1,n-1,j+1); v4=(i,n-1,j+1)
                elif face=="z0":
                    v1=(i,j,0); v2=(i+1,j,0); v3=(i+1,j+1,0); v4=(i,j+1,0)
                elif face=="zN":
                    v1=(i,j,n-1); v2=(i+1,j,n-1); v3=(i+1,j+1,n-1); v4=(i,j+1,n-1)
                for (a,b,c) in [(v1,v2,v3),(v1,v3,v4)]:
                    glNormal3fv(normals[a]); glVertex3fv(positions[a])
                    glNormal3fv(normals[b]); glVertex3fv(positions[b])
                    glNormal3fv(normals[c]); glVertex3fv(positions[c])
        glEnd()
    glDisable(GL_LIGHTING)

# ------------------ Reset ------------------
def reset():
    global positions, velocities
    positions[:], velocities[:] = make_grid(GRID_N, SPACING)
    init_springs()

# ------------------ Main ------------------
def main():
    global paused
    pygame.init()
    screen_size=(1200,800)
    pygame.display.set_mode(screen_size, DOUBLEBUF|OPENGL)
    pygame.display.set_caption("3D Deformation with Cutting")

    glEnable(GL_DEPTH_TEST)
    glClearColor(0.08,0.09,0.12,1)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, screen_size[0]/screen_size[1], 0.1, 200.0)
    glMatrixMode(GL_MODELVIEW)

    clock=pygame.time.Clock()
    mouse_down=False
    cam_yaw,cam_pitch=0.7,0.4
    cam_dist=GRID_N*SPACING*3.0

    running=True
    while running:
        dt_ms=clock.tick(60)
        for event in pygame.event.get():
            if event.type==QUIT: running=False
            elif event.type==KEYDOWN:
                if event.key==K_ESCAPE: running=False
                elif event.key==K_SPACE: paused=not paused
                elif event.key==K_r: reset()
            elif event.type==MOUSEBUTTONDOWN:
                if event.button==1: mouse_down=True
                elif event.button==3: # right click = cut
                    mx,my=pygame.mouse.get_pos()
                    apply_cut(mx,my,screen_size[0],screen_size[1],CUT_RADIUS)
                elif event.button==4: cam_dist=max(1.0,cam_dist-0.5)
                elif event.button==5: cam_dist+=0.5
            elif event.type==MOUSEBUTTONUP:
                if event.button==1: mouse_down=False
            elif event.type==MOUSEMOTION:
                if pygame.mouse.get_pressed()[2]:
                    dx,dy=event.rel
                    cam_yaw+=dx*0.01; cam_pitch+=dy*0.01
                    cam_pitch=max(-1.4,min(1.4,cam_pitch))

        if mouse_down:
            mx,my=pygame.mouse.get_pos()
            apply_interaction(mx,my,screen_size[0],screen_size[1],INTERACTION_FORCE,interaction_radius)

        if not paused:
            step_sim(DT)

        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        cam_x=cam_dist*math.cos(cam_yaw)*math.cos(cam_pitch)
        cam_y=cam_dist*math.sin(cam_pitch)
        cam_z=cam_dist*math.sin(cam_yaw)*math.cos(cam_pitch)
        gluLookAt(cam_x,cam_y,cam_z, 0,0,0, 0,1,0)

        draw_surface()
        pygame.display.flip()

    pygame.quit(); sys.exit()

if __name__=="__main__":
    main()
