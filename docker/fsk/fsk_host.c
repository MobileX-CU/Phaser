/* Host test of the FSK decoder of millimobile/src/main.c. The section "Comms" (update_comms and its helpers) is cut
 * from the authors' file by run_demo.py into comms_section.h; only the Zephyr calls are replaced here.
 * The signal is SYNTHETIC: square wave of the power supply + Gaussian noise, sampled at 100 Hz (ADC_TIME 10 ms).
 * The firmware converts the 12 bit differential reading with resolution 12 instead of 11 (adc_raw_to_millivolts, not
 * the _dt variant of Zephyr), so its "mV" are half of the voltage at the input. It is not known which of the two the
 * paper reports, so the last argument selects it.
 * usage: fsk_host <frequency Hz, 0 = DC> <peak-to-peak mV> <noise sigma mV> <seconds> <seed> <input mV per given mV>
 *        last argument 2: the given mV are the values that the firmware computes; 1: they are the voltage at the input
 * prints: number of robot steps, steps decoded as STRAIGHT, LEFT, RIGHT */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define NRFX_ABS(a) ((a) < 0 ? -(a) : (a))
#define STRAIGHT 0
#define LEFT 1
#define RIGHT 2
static int64_t now_ms = 1000;
static int64_t k_uptime_get(void) { return now_ms; }
uint8_t motion_state = STRAIGHT;

#include "comms_section.h"

static double gauss(void)
{
	double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
	return sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
}

int main(int argc, char **argv)
{
	if (argc != 7) {
		return 2;
	}
	double f = atof(argv[1]), p2p = atof(argv[2]), sigma = atof(argv[3]), seconds = atof(argv[4]),
	       scale = atof(argv[6]);
	srand((unsigned)atoi(argv[5]));
	double phase = (double)rand() / RAND_MAX;
	const double lsb = 3600.0 / 2048.0; /* mV at the input per count: 12 bit differential, gain 1/6, 0.6 V reference */
	int count[4] = {0, 0, 0, 0}, steps = 0;
	initComms();
	for (int i = 0; i < (int)(seconds * 100); i++) {
		double t = i * 0.01, s = 0.0;
		if (f > 0) {
			s = fmod(t * f + phase, 1.0) < 0.5 ? p2p / 2 : -p2p / 2;
		}
		now_ms += 10;
		int raw = (int)floor(scale * (s + sigma * gauss()) / lsb);
		update_comms((int)floor(raw * 3600.0 / 4096.0)); /* as in readADC() of main.c */
		if (t >= 1.0 && i % 15 == 0) { /* ROBOT_STEP_TIME 150 ms; first second = settling */
			steps++;
			count[motion_state & 3]++;
		}
	}
	printf("%d %d %d %d\n", steps, count[STRAIGHT], count[LEFT], count[RIGHT]);
	return 0;
}
