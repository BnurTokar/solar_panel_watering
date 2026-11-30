"""Webots Mavic 2 Pro temizlik testi.

1. Kalkış noktasının 2 metre üzerine çık.
2. Hedef konumda kesintisiz 5 saniye kal.
3. Su konisini 5 saniye görünür yap.
4. Suyu kapat ve aynı konumda havada bekle.
"""

import json
import sys

from controller import Supervisor


def clamp(value, minimum, maximum):
    return min(max(value, minimum), maximum)


def find_water_transparency(robot):
    """Drone'un bodySlot alanındaki su konisinin transparency alanını bul."""
    drone_node = robot.getSelf()
    if drone_node is None:
        raise RuntimeError(
            "Drone düğümüne erişilemedi. "
            "cleaning_drone üzerinde supervisor alanını TRUE yap."
        )

    body_slot = drone_node.getField("bodySlot")
    if body_slot is None:
        raise RuntimeError(
            "bodySlot alanı bulunamadı. Bu controller'ın "
            "cleaning_drone Mavic2Pro modeline atandığını kontrol et."
        )

    nodes = [body_slot.getMFNode(i) for i in range(body_slot.getCount())]
    cone_shapes = []

    while nodes:
        node = nodes.pop()
        if node is None:
            continue

        if node.getTypeName() == "Shape":
            geometry = node.getField("geometry").getSFNode()
            if geometry is not None and geometry.getTypeName() == "Cone":
                cone_shapes.append(node)
            continue

        children = node.getField("children")
        if children is not None:
            for i in range(children.getCount()):
                nodes.append(children.getMFNode(i))

    if len(cone_shapes) != 1:
        raise RuntimeError(
            f"cleaning_drone bodySlot içinde {len(cone_shapes)} adet Cone bulundu. "
            "Bu test için su konisini bodySlot > Pose > children > Shape "
            "altına yerleştir ve Shape'in geometry alanını Cone yap."
        )

    appearance = cone_shapes[0].getField("appearance").getSFNode()
    if appearance is None or appearance.getTypeName() != "PBRAppearance":
        raise RuntimeError(
            "Su konisi bulundu. Koniyi içeren Shape'in appearance alanına "
            "PBRAppearance ekle."
        )

    return appearance.getField("transparency")


def run_robot(robot):
    step_ms = int(robot.getBasicTimeStep())

    # Inspection controller ile aynı panel sırası ve dünya koordinatları.
    rows = [
        (0.41, [-0.02, 3.03, 5.93, 8.62, 11.4, 14.5, 17.3]),
        (-3.97, [0, 3.11, 6.02, 8.72, 11.3, 14.2, 16.9]),
        (-7.0, [0, 3.11, 6.02, 8.72, 11.3, 14.2, 16.9]),
        (-10.5, [0, 3.11, 6.02, 8.72, 11.3, 14.2, 16.9]),
    ]
    panel_positions = [(x, y) for x, y_values in rows for y in y_values]

    # Önceki tek panel testindeki dünya yüksekliği ve süreler.
    wash_z = 5.74
    takeoff_seconds = 4.0
    transit_seconds = 8.0
    settle_seconds = 5.0
    spray_seconds = 5.0
    return_seconds = 8.0
    landing_seconds = 4.0

    drone = robot.getSelf()
    position = drone.getField("translation")
    rotation = drone.getField("rotation")
    home = list(position.getSFVec3f())
    above_home = [home[0], home[1], wash_z]

    water = find_water_transparency(robot)
    water.setSFFloat(1.0)

    receiver = robot.getDevice("cleaning_jobs_rx")
    receiver.enable(step_ms)

    def step_at(point):
        position.setSFVec3f(point)
        rotation.setSFRotation([0, 0, 1, 0])
        drone.resetPhysics()
        if robot.step(step_ms) == -1:
            raise SystemExit

    def move_to(target, seconds):
        start = list(position.getSFVec3f())
        start_time = robot.getTime()

        while True:
            progress = min((robot.getTime() - start_time) / seconds, 1.0)
            point = [
                a + (b - a) * progress
                for a, b in zip(start, target)
            ]
            step_at(point)
            if progress >= 1.0:
                return

    def hold_at(point, seconds):
        end_time = robot.getTime() + seconds
        while robot.getTime() < end_time:
            step_at(point)

    def wash_panel(panel_id):
        x, y = panel_positions[panel_id - 1]
        target = [x, y, wash_z]

        print(f"[CLEANING] Panel {panel_id:02d} konumuna gidiliyor.", flush=True)
        move_to(target, transit_seconds)
        hold_at(target, settle_seconds)

        print(f"[CLEANING] Panel {panel_id:02d}: SU AÇIK.", flush=True)
        water.setSFFloat(0.35)
        hold_at(target, spray_seconds)
        water.setSFFloat(1.0)

        dirt = robot.getFromDef(f"DIRT_{panel_id}")
        if dirt is None:
            print(
                f"[CLEANING] Panel {panel_id:02d} yıkandı, "
                f"ancak sahnede DIRT_{panel_id} bulunamadı.",
                flush=True,
            )
            return

        # field.wbt içindeki DIRT düğümleri dünya koordinatlarında.
        # Aynı panel yeniden yıkanırsa kiri tekrar tekrar aşağı kaydırma.
        dirt_position = dirt.getField("translation")
        dirt_x, dirt_y, dirt_z = dirt_position.getSFVec3f()
        hidden_z = 3.74 - 5.0
        dirt_position.setSFVec3f([dirt_x, dirt_y, min(dirt_z, hidden_z)])

        print(f"[CLEANING] Panel {panel_id:02d} temizlendi. SU KAPALI.", flush=True)

    print("[CLEANING] İstasyonda kirli panel listesi bekleniyor.", flush=True)

    while True:
        step_at(home)

        while receiver.getQueueLength() > 0:
            try:
                report = json.loads(receiver.getString())
            except (UnicodeError, ValueError):
                print("[CLEANING] Geçersiz mesaj atlandı.", flush=True)
                continue
            finally:
                receiver.nextPacket()

            if not isinstance(report, dict) or report.get("type") != "inspection_complete":
                continue

            panel_ids = report.get("dirty_panels")
            if not isinstance(panel_ids, list) or not all(
                type(i) is int and 1 <= i <= len(panel_positions)
                for i in panel_ids
            ):
                print("[CLEANING] Geçersiz panel listesi. Görev başlatılmadı.", flush=True)
                continue

            # Sırayı koru. Bir panel iki kez bildirilirse bir kez yıka.
            panel_ids = list(dict.fromkeys(panel_ids))
            print(f"[CLEANING] Liste alındı: {panel_ids}", flush=True)

            if not panel_ids:
                print("[CLEANING] Kirli panel yok. Drone istasyonda.", flush=True)
                continue

            print(f"[CLEANING] Kalkış. Yıkanacak panel sayısı: {len(panel_ids)}", flush=True)
            move_to(above_home, takeoff_seconds)

            for panel_id in panel_ids:
                wash_panel(panel_id)

            print("[CLEANING] Son panel tamamlandı. Üsse dönülüyor.", flush=True)
            move_to(above_home, return_seconds)
            move_to(home, landing_seconds)
            print("[CLEANING] İniş tamamlandı. Drone istasyonda.", flush=True)


if __name__ == "__main__":
    run_robot(Supervisor())