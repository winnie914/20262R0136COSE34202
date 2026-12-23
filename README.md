# 20262R0136COSE34202
#!/usr/bin/env python3
import argparse
import time

import requests


# ---------- Your work: edit the methods in this class ----------
class Algorithm:
    """Self-contained Bayesian semi-Markov controller for both test networks."""

    def __init__(self):
        import random
        self._rng = random.Random()
        self._week = 0
        self._week_log_odds = 0.0
        self._own_w1_50_counts = (22, 125, 318, 338, 158, 35, 4)
        self._week_detect_noise = 0.04
        self._own_low_50_counts = [86,70,74,74,67,57,31,23,9,9,2]
        self._own_high_50_counts = [1,1,2,7,13,36,57,72,81,66,52,57,31,13,8,1]
        self._own_low_samples = [i for i, n in enumerate(self._own_low_50_counts) for _ in range(n)]
        self._own_high_samples = [i + 28 for i, n in enumerate(self._own_high_50_counts) for _ in range(n)]
        self._max_bid = 43
        self._lik = []
        self._gain = []
        for b in range(self._max_bid + 1):
            dist = []
            reward = []
            for mode_caps in (self._own_low_samples, self._own_high_samples):
                probs = [0.0] * (b + 1)
                gain = 0.0
                for x in mode_caps:
                    delivered = min(b, x)
                    probs[delivered] += 1.0
                    penalty = (3*(b - delivered) + 1) // 2
                    gain += delivered - penalty
                probs = [x/len(mode_caps) for x in probs]
                dist.append(probs)
                reward.append(gain / len(mode_caps))
            self._lik.append(dist)
            self._gain.append(reward)
        self._candidates = list(range(1, 12)) + list(range(20, 39))
        self._switch = [(0.0, .02, .03, .25, .17, .25, .34, .52, 1.0),
                        (0.0, .02, .03, .27, .17, .26, .33, .39, 1.0)]
        self._belief = [[0.0] * 9 for _ in range(2)]
        self._belief[0][1] = .5
        self._belief[1][1] = .5
        self._value_grid = [max((1-i/1000)*self._gain[b][0]+(i/1000)*self._gain[b][1] for b in self._candidates) for i in range(1001)]
        self._beta = 1.0
        self._noise = .03
        self._week1_p20 = .2
        self._w1_base=19
        self._w1_streak=0
        self._w1_trigger=10
        self._w1_step_trigger=2
        self._w1_start=840


    def _predict(self):
        bnext = [[0.0] * 9 for _ in range(2)]
        for mode in (0, 1):
            for age in range(1, 9):
                mass = self._belief[mode][age]
                sw = self._switch[mode][age]
                bnext[mode][min(age + 1, 8)] += mass * (1.0 - sw)
                bnext[1 - mode][1] += mass * sw
        self._belief = bnext


    def _observe(self, bid, delivered):
        likelihood = []
        for mode in (0,1):
            l = self._lik[min(bid,self._max_bid)][mode]
            if bid <= self._max_bid and delivered < len(l):
                prob = l[delivered]
            else:
                prob = 0.0
            prob = (1-self._noise)*prob + self._noise/(max(bid,1)+1)
            likelihood.append(prob)
        for mode in (0,1):
            for age in range(1,9):
                self._belief[mode][age] *= likelihood[mode]
        total = sum(sum(x) for x in self._belief)
        if total <= 1e-40:
            self._belief = [[0.0] * 9 for _ in range(2)]
            self._belief[0][1] = .5
            self._belief[1][1] = .5
        else:
            for mode in (0,1):
                for age in range(1,9):
                    self._belief[mode][age] /= total


    def _update_week(self, bid, delivered, rnd):
        import math
        if rnd > 200 or bid < 18 or bid > self._max_bid:
            return
        if bid <= 23 and delivered == bid:
            return
        if delivered < 0 or delivered > bid:
            return
        w1_count = sum(n for i, n in enumerate(self._own_w1_50_counts)
                       if min(bid, i + 17) == delivered)
        w1_prob = w1_count / 1000.0
        w2_prob = .5 * (self._lik[bid][0][delivered] + self._lik[bid][1][delivered])
        floor = self._week_detect_noise / (bid + 1)
        w1_prob = (1.0 - self._week_detect_noise) * w1_prob + floor
        w2_prob = (1.0 - self._week_detect_noise) * w2_prob + floor
        evidence = max(-4.5, min(4.5, math.log(w1_prob / w2_prob)))
        self._week_log_odds = max(-15.0, min(15.0, self._week_log_odds + evidence))
        if rnd >= 2:
            if self._week == 0:
                if self._week_log_odds >= 6.0:
                    self._week = 1
                elif self._week_log_odds <= -6.0:
                    self._week = 2
                elif rnd >= 6:
                    self._week = 1 if self._week_log_odds >= 0 else 2
            elif self._week == 1 and self._week_log_odds <= -8.0:
                self._week = 2
            elif self._week == 2 and self._week_log_odds >= 8.0:
                self._week = 1

    def _future_best(self, p_high):
        ph = max(0.0, min(1.0, p_high))
        ix = min(1000, max(0,int(ph*1000 + 0.5)))
        return self._value_grid[ix]

    def choose_bid(self, observation: dict) -> int:
        rnd = int(observation['round'])
        remaining = int(observation['player']['remaining'])
        if remaining <= 0:
            return 0
        if rnd == 1:
            return min(24, remaining)
        if self._week == 0 and self._week_log_odds >= 0:
            return min(22, remaining)
        if self._week == 1:
            bid = self._w1_base
            if self._rng.random() <= self._week1_p20:
                bid += 1
                return min(bid, remaining)
            if self._rng.random() < 0:
                bid += 1
            
            return min(bid, remaining)


        low = sum(self._belief[0])
        high = sum(self._belief[1])
        if low + high < 1e-20:
            low=high=.5
        p = high / (low + high)
        hh = sum(self._belief[1][a] * (1-self._switch[1][a]) for a in range(1,9))
        lh = sum(self._belief[0][a] * self._switch[0][a] for a in range(1,9))
        best_bid = 2
        best_value = -float('inf')
        for bid in self._candidates:
            if bid > remaining:
                continue
            immediate = (1-p)*self._gain[bid][0] + p*self._gain[bid][1]
            if self._beta:
                information = 0.0
                low_l, high_l = self._lik[bid]
                for d in range(bid+1):
                    ql = (1-p)*low_l[d]
                    qh = p*high_l[d]
                    prob = ql + qh
                    if prob > 1e-10:
                        next_high = (hh * high_l[d] + lh * low_l[d]) / prob
                        information += prob * self._future_best(next_high)
                immediate += self._beta * information
            if immediate > best_value:
                best_value, best_bid = immediate, bid
        
        if best_bid >= 28:
            for _ in range(3):
                if self._rng.random() <= 0.18:
                    best_bid += 1
                    if self._rng.random() < 0.0: 
                          best_bid += 1
                    return min(remaining, best_bid)
        elif best_bid == 2 and self._rng.random() < .20:
            best_bid = 3

        return min(remaining, best_bid)
    def on_result(self, result: dict) -> None:
        rnd = int(result['round'])
        bid = int(result['bid'])
        delivered = int(result['delivered'])
        self._update_week(bid, delivered, rnd)
        if self._week == 1:
            if rnd >= self._w1_start:
                if int(result["lost"]) == 0 and bid >= self._w1_base:
                    self._w1_streak += 1
                    if self._w1_streak >= (self._w1_trigger if self._w1_base == 19 else self._w1_step_trigger):
                        self._w1_base = min(34, self._w1_base + 1)
                        self._w1_streak = 0
                else:
                    self._w1_streak = 0
                    if self._w1_base >= 20:
                        self._w1_base = max(19,self._w1_base - (2 if int(result["lost"])>=3 else 1))
        self._observe(bid, delivered)
        self._predict()


# ---------- HTTP client: leave the code below unchanged ----------
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "1111", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
