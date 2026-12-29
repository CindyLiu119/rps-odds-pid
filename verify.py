"""Reproduce the numerical examples using Python 3.9+ and its standard library."""
from fractions import Fraction as F
from math import comb, sqrt, isclose
from pathlib import Path
from xml.etree import ElementTree


def samples(p, count):
    seed = 20261229
    away = 0
    for n in range(1, count+1):
        seed = (1664525*seed+1013904223) % 2**32
        away += F(seed, 2**32) < p
        home = n-away
        duty = F(away, n)
        odds = F(away, home) if home else None
        if home:
            assert odds/(1+odds) == duty
        else:
            assert duty == 1
        yield away, home, odds, duty


def match(home, away):
    if min(*home, *away) < 0 or not sum(home) * sum(away):
        raise ValueError("Invalid weights")
    outcomes = [0, 0, 0]
    for i, x in enumerate(home):
        for j, y in enumerate(away):
            outcomes[(j-i) % 3] += x*y
    d, x, y = outcomes
    if x+y == 0:
        return None
    q = F(y, x+y)
    return q*q*(3-2*q)


def pid(start, gains, steps=100):
    kp, ki, kd = gains
    values = [start]
    previous = 1-start
    integral = 0
    for _ in range(steps):
        error = 1-values[-1]
        raw = start+kp*error+ki*(integral+error)+kd*(error-previous)
        u = min(6, max(0, raw))
        if (raw-u)*error <= 0:
            integral += error
        previous = error
        values.append(.85*values[-1]+.15*u)
    return values


def settling(values):
    return max((i for i, value in enumerate(values) if abs(value-1) > .02), default=-1)+1


if __name__ == "__main__":
    a, b = (50,30,20), (20,30,50)
    p = match(a,b)
    assert p == F(37,71)**2*(3-2*F(37,71))
    assert match(a,b)+match(b,a) == 1
    assert match((1,0,0),(1,0,0)) is None
    assert match((1,0,0),(0,1,0)) == 0
    assert match(a,a) == F(1,2)
    print("Away win, odds:", float(p), float(p/(1-p)))
    assert list(samples(0, 100))[-1] == (0, 100, 0, 0)
    assert list(samples(1, 100))[-1] == (100, 0, None, 1)
    away, home, odds, duty = list(samples(p, 1000))[-1]
    print("PWM A, H, odds, duty:", away, home, float(odds), float(duty))
    for file in Path(__file__).parent.glob("*.svg"):
        root = ElementTree.parse(file).getroot()
        if file.name == "n_pwm.svg":
            labels = "".join(root.itertext())
            assert f"{float(odds):.4f}" in labels and f"{float(duty):.2%}" in labels
    for n in (100,1000,10000):
        se = 2/sqrt(n)
        lo, hi = 1-1.96*se, 1+1.96*se
        mass = sum(comb(n,j) for j in range(n) if lo <= j/(n-j) <= hi)
        print("N, SE, bounds, exact coverage:", n, se, lo, hi, mass/2**n)
    for start, expected in [(2,25),(.5,13),(1,0)]:
        y = pid(start,(2,.26,.5))
        assert settling(y) == expected
        print("Initial, settling, final, min, max:", start, settling(y), y[-1], min(y), max(y))
    assert isclose(pid(2,(0,0,0))[-1],2)
