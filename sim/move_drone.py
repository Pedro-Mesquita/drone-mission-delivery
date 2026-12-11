"""Moves the simulated drone from where it was switched on to where it takes off.

    python sim/move_drone.py NORTH EAST [--base-url URL]

On the field the drone may be switched on in one place and carried to the
takeoff point: the NED origin of the UAV API (where the EKF got its first
position) then stays where it was switched on, while HOME is set at the next
arming. This stands in for the carrying: it flies NORTH EAST meters from where
the drone is, lands and disarms. Run it before the mission, in scenarios whose
`move_command` (worlds/<name>.json, written by make_world.py) says so.
"""

import argparse
import logging
import time

from drone_mission_core import Drone, NedPosition

ALTITUDE = 2  # meters; low, it only crosses the ground beside the track
TOLERANCE = 0.1  # meters; the mission's own takeoff point is measured from here
TIMEOUT = 60.0  # seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("north", type=float, help="meters to the north of where it is")
    parser.add_argument("east", type=float, help="meters to the east of where it is")
    parser.add_argument("--base-url", default="http://127.0.0.1:8020", help="UAV API address")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with Drone(args.base_url) as drone:
        start = drone.get_ned_position()
        target = NedPosition(north=start.north + args.north, east=start.east + args.east,
                             altitude=ALTITUDE)
        drone.arm()
        drone.takeoff(ALTITUDE)
        drone.go_to_ned(target)
        deadline = time.monotonic() + TIMEOUT
        while not drone.has_arrived_ned(target, TOLERANCE, horizontal=True):
            if time.monotonic() > deadline:
                logging.error("did not reach %s in %.0f s: landing where it is", target, TIMEOUT)
                break
            time.sleep(0.2)
        drone.land()
        logging.info("from %s to %s (NED of the UAV API)", start, drone.get_ned_position())


if __name__ == "__main__":
    main()
