"""Local passing constraints for the RDA state/control subproblem.

All stations are on the unchanged rear-axle reference. A passing side bounds
the local prediction only. The nonlinear rollout is checked before execution.
"""
import math

import cvxpy as cp
import numpy as np


class LocalPassage:
    def __init__(self, mpc, axle, front, rear, width):
        self.mpc = mpc
        self.axle = axle
        self.front = front
        self.rear = rear
        self.width = width
        solver = mpc.rda
        n = mpc.receding
        self.normals = cp.Parameter((2, n), value=np.zeros((2, n)))
        self.bounds = cp.Parameter(n, value=np.zeros(n))
        side = cp.sum(cp.multiply(self.normals, solver.indep_s[:2, 1:]), axis=0)
        # Slack keeps the first steps reachable from a stopped or offset pose.
        # A rollout which still overlaps a body or curb is never executable.
        penalty = 65. * cp.sum_squares(cp.pos(self.bounds - side))
        self.guide_gain = cp.Parameter(nonneg=True,value=0.)
        self.guide_target = cp.Parameter((3,n),value=np.zeros((3,n)))
        # Soft position/heading corridor for requests that park immediately
        # beyond a vehicle. The upstream global tracking cost stays active.
        residual = self.guide_gain*solver.indep_s[:,1:] - self.guide_target
        penalty += 35.*cp.sum_squares(cp.pos(cp.abs(residual)-.035))
        self.previous = cp.Parameter(2, value=np.zeros(2))
        self.delta = cp.Parameter(2, nonneg=True, value=np.ones(2))
        base = solver.prob_su
        solver.prob_su = cp.Problem(cp.Minimize(base.objective.expr + penalty),
            base.constraints + [cp.abs(solver.indep_u[:, 0]-self.previous) <= self.delta,
                                solver.indep_u[0] >= 0])
        self.reset()

    def reset(self):
        self.dock = None
        self.return_passage = None
        self.last_tick = None
        self.dock_station = 0.
        self.side = 0
        self.last_steer = 0.
        self.box_history = []
        self.last_gap = math.inf
        self.threat_near = None
        self.threat_lead = 0.
        self.normals.value.fill(0.)
        self.bounds.value.fill(0.)

    def gaps(self, poses, boxes):
        """Signed separating-axis clearance of each oriented body to the nearest box."""
        q = np.atleast_2d(poses)
        u = np.column_stack((np.cos(q[:,2]),np.sin(q[:,2])))
        n = u[:,::-1]*[-1.,1.]
        half = (self.front+self.rear)/2
        centres = q[:,:2]+u*((self.front-self.rear)/2)
        gaps = np.full(len(q),np.inf)
        for box in boxes:
            lo,hi = box.min(axis=0),box.max(axis=0)
            b = (hi-lo)/2
            delta = (lo+hi)/2-centres
            world = abs(delta)-b-abs(u)*half-abs(n)*self.width
            along = abs(np.sum(delta*u,axis=1))-half-abs(u)@b
            side = abs(np.sum(delta*n,axis=1))-self.width-abs(n)@b
            gaps = np.minimum(gaps,np.maximum.reduce([world[:,0],world[:,1],along,side]))
        return gaps

    def overlap(self, poses, boxes, pad):
        return bool(np.any(self.gaps(poses,boxes)<=pad))

    def on_road(self, poses, drivable):
        if getattr(self,"road_sweep",None) is not None:
            return self.road_sweep(poses)
        return not drivable or all(drivable(*q) for q in poses)

    def sample(self, stations):
        route = self.mpc.route
        return np.column_stack([np.interp(stations, route.stations, col)
                                for col in self.mpc.reference_samples.T])

    def passage(self, station, boxes, speed, drivable, visible, now):
        route = self.mpc.route
        end = min(route.stations[-1], station + 30.)
        ss = np.arange(max(0., station-5.), end+.01, .35)
        if not len(ss):
            return []
        refs = self.sample(ss)
        u = np.column_stack((np.cos(refs[:, 2]), np.sin(refs[:, 2])))
        n = u[:, ::-1]*[-1., 1.]
        centre = refs[:, :2]+self.axle*u
        threats = []
        oncoming = []
        history = []
        for box in boxes:
            mid = np.mean(box, axis=0)
            matches = [(np.linalg.norm(mid-old), old, stamp, vel)
                       for old, stamp, vel in self.box_history if 0 <= now-stamp < 2.]
            velocity = np.zeros(2)
            anchor, stamp = mid, now
            if matches:
                distance, old, stamp, velocity = min(matches, key=lambda item:item[0])
                if distance < 2.5:
                    if now-stamp >= .30:
                        velocity = .5*velocity + .5*(mid-old)/(now-stamp)
                        stamp = now
                    else:
                        anchor = old
                else:
                    stamp, velocity = now, np.zeros(2)
            history.append((anchor, stamp, velocity))
            j = np.argmin(np.linalg.norm(centre-mid, axis=1))
            if velocity@u[j] < -.75:
                oncoming.append((box, velocity))
            delta = box-centre[j]
            along, across = delta@u[j], delta@n[j]
            if across.min() > self.width+.18 or across.max() < -self.width-.18:
                continue
            near, far = ss[j]+along.min()-self.front, ss[j]+along.max()+self.rear
            if far+.6 < station or near > min(station+17.,route.stations[-1]+.12) or far < ss[0]:
                continue
            threats.append((near, far, across.min(), across.max()))
        self.oncoming_conflict = bool(oncoming)
        self.box_history = history
        if not threats:
            self.threat_near = None
            self.threat_lead = 0.
            return []
        ordered = sorted(threats)
        near, far, lo, hi = ordered[0]
        # A parked car often produces separate clusters at the bumper, side
        # and wheels. Keep the passing side until the rear clears them all.
        for a,b,c,d in ordered[1:]:
            if a > far+2.:
                break
            far,lo,hi = max(far,b),min(lo,c),max(hi,d)
        self.threat_near = near
        self.threat_lead = max(6., min(12., math.sqrt(32.*max(abs(lo), abs(hi), 1.))))
        # Select the side of the first obstruction. Vehicles or walls beside it
        # are separately checked against the full swept returning manoeuvre.
        far = min(end, far+.55)
        candidates = []
        for sign in ((self.side,-self.side) if self.side else (-1,1)):
            shift = lo-self.width-.85 if sign<0 else hi+self.width+.85
            if abs(shift)>6. or sign*shift<=0:
                continue
            lead = max(6., min(12., math.sqrt(32.*abs(shift))))
            # Recovery toward the near curb requires a shallower heading than
            # the move into the open lane (the rear overhang swings outward).
            recovery = max(11.,1.7*lead)
            def offsets(s, shift=shift, lead=lead, recovery=recovery):
                fraction = np.clip((s-near+lead)/lead,0.,1.)
                out = np.clip((s-far)/recovery,0.,1.)
                return shift*(fraction**2*(3-2*fraction)-out**2*(3-2*out))
            if route.stations[-1]-far < 2.5*self.mpc.L:
                # At a parking goal the reference itself can already bend
                # away from the object. Compute only the lateral clearance
                # still missing at each individual body pose and close the
                # passage with zero offset and slope at the requested pose.
                knots = np.linspace(max(0.,station-6.),end,max(2,int((end-station+6)/.20)))
                terminal = self.sample(knots)
                u = np.column_stack((np.cos(terminal[:,2]),np.sin(terminal[:,2])))
                n = u[:,::-1]*[-1.,1.]
                centre = terminal[:,:2]+self.axle*u
                required = np.zeros(len(knots))
                for box in boxes:
                    delta = box[None,:,:]-centre[:,None,:]
                    along = np.sum(delta*u[:,None,:],axis=2)
                    lateral = np.sum(delta*n[:,None,:],axis=2)
                    conflict = ((along.min(axis=1)<self.front+.22)
                                & (along.max(axis=1)>-self.rear-.22)
                                & (lateral.min(axis=1)<self.width+.22)
                                & (lateral.max(axis=1)>-self.width-.22))
                    edge = (sign*lateral).max(axis=1)+self.width+.35
                    required = np.maximum(required,np.where(conflict,edge,0.))
                if required[-1]>.01:
                    continue
                envelope = np.zeros(len(knots))
                for s0,amount in zip(knots,required):
                    if amount<=0.:
                        continue
                    span = np.where(knots<=s0,lead,min(recovery,max(.2,end-s0-.4)))
                    t = np.clip(1.-abs(knots-s0)/span,0.,1.)
                    envelope = np.maximum(envelope,amount*t*t*(3.-2.*t))
                def offsets(s,knots=knots,values=sign*envelope):
                    return np.interp(s,knots,values)
            check = np.linspace(max(station,near-lead), min(end,far+recovery), 35)
            poses = self.sample(check)
            left = np.column_stack((-np.sin(poses[:, 2]),np.cos(poses[:, 2])))
            moved = poses[:, :2]+left*offsets(check)[:,None]
            # A displaced rear axle follows its tangent.
            ds = np.diff(moved,axis=0)
            headings = np.arctan2(ds[:,1],ds[:,0])
            poses[:,2] = np.r_[headings,headings[-1]]
            poses[:,:2] = moved+self.axle*np.column_stack((np.cos(poses[:,2]),np.sin(poses[:,2])))
            if self.overlap(poses,boxes,.06):
                continue
            if not self.on_road(poses,drivable):
                continue
            if sign>0:
                if any(self.overlap(poses,[box+v*dt],.4)
                       for box,v in oncoming for dt in (0.,1.,2.,3.)):
                    continue
                furthest = min(near+1.,station+max(3.,speed*1.8))
                checks = [poses[np.argmax(abs(offsets(check))),:2],
                          poses[np.argmin(abs(check-furthest)),:2]]
                if visible and not all(visible(pt) for pt in checks):
                    continue
            candidates.append((sign,offsets))
        return candidates or [None]

    def passage_reference(self, stations, choice):
        _, offset = choice
        def position(ss):
            refs = self.sample(ss)
            n = np.column_stack((-np.sin(refs[:,2]),np.cos(refs[:,2])))
            return refs[:,:2]+offset(ss)[:,None]*n
        xy = position(stations)
        tangent = position(stations+.05)-position(stations-.05)
        yaw = np.arctan2(tangent[:,1],tangent[:,0])
        return np.column_stack((xy,yaw))

    def constrain(self, station, speed, choice, heading):
        if choice is None:
            self.normals.value = np.zeros_like(self.normals.value)
            self.bounds.value = np.zeros_like(self.bounds.value)
            return
        sign, offset = choice
        ss = station + np.arange(1,self.mpc.receding+1)*self.mpc.dt*speed
        refs = self.sample(ss)
        normal = sign*np.column_stack((-np.sin(refs[:,2]), np.cos(refs[:,2])))
        self.normals.value = normal.T
        self.bounds.value = np.sum(normal*refs[:,:2],axis=1)+sign*offset(ss)
        # The rear axle lags the nose during a lane change. A position-only
        # separating plane can leave the car pointing into the opposite curb.
        # Include the tangent of the certified local passage in the soft tube.
        corridor = self.passage_reference(ss,choice)
        corridor[:,2] = heading+np.arctan2(np.sin(corridor[:,2]-heading),np.cos(corridor[:,2]-heading))
        self.guide_gain.value = 1.
        self.guide_target.value = corridor.T

    def parking_corridor(self,state,station,boxes,drivable,visible):
        end = self.mpc.reference_samples[-1]
        if self.mpc.route.stations[-1]-station > 21.:
            self.dock = None
            return None
        def safe(rear):
            p = rear.copy()
            p[:,:2] += self.axle*np.column_stack((np.cos(p[:,2]),np.sin(p[:,2])))
            return (not self.overlap(p,boxes,.20)
                    and self.on_road(p,drivable))
        if self.dock is not None:
            nearest = np.linalg.norm(self.dock[:,:2]-state[:2,0],axis=1).argmin()
            ahead = self.dock[min(len(self.dock)-1,nearest+12),:2]
            if safe(self.dock[nearest:]) and (not visible or visible(ahead)):
                return self.dock
            self.dock = None
        # An obstacle in the middle of a long approach needs a complete pass.
        # Reserve terminal manoeuvres for obstacles beside the parking bay.
        if not any(np.linalg.norm(np.maximum(0.,np.maximum(box.min(axis=0)-end[:2],
                                                           end[:2]-box.max(axis=0)))) < 3.*self.mpc.L
                   for box in boxes):
            return None
        guide = self.sample(np.linspace(station,self.mpc.route.stations[-1],50))
        if not boxes or safe(guide):
            return None
        start = state[:,0]
        delta = end[:2]-start[:2]
        length = np.linalg.norm(delta)
        if length < .3:
            return None
        u0,u1 = np.column_stack((np.cos([start[2],end[2]]),np.sin([start[2],end[2]])))
        if min(u0@delta,u1@delta) < .65*length:
            return None
        t = np.linspace(0.,1.,max(18,math.ceil(length/.25)))[:,None]
        a = 10*delta-length*(6*u0+4*u1)
        b = -15*delta+length*(8*u0+7*u1)
        c = 6*delta-3*length*(u0+u1)
        base = start[:2]+length*u0*t+a*t**3+b*t**4+c*t**5
        vel = length*u0+3*a*t**2+4*b*t**3+5*c*t**4
        bump = 64*(t*(1.-t))**3
        slope = 192*(t*(1.-t))**2*(1.-2*t)
        normal = np.array([-delta[1],delta[0]])/length
        for shift in [0.]+[s*k for k in np.arange(.25,3.76,.25) for s in (-1.,1.)]:
            xy = base + normal*(shift*bump)
            tangent = vel + normal*(shift*slope)
            yaw = np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
            ds = np.maximum(1.e-7,np.linalg.norm(np.diff(xy,axis=0),axis=1))
            if max(abs(np.arctan2(2*self.mpc.L*np.sin(np.diff(yaw)/2),ds))) > self.mpc.car_tuple.max_speed[1]:
                continue
            rear = np.column_stack((xy,yaw))
            if safe(rear) and (not visible or visible(xy[len(xy)//2])):
                self.dock = rear
                self.dock_station = 0.
                return rear
        return None

    def solve(self, state, speed, obstacles, boxes, drivable, visible, measured, now, tick):
        mpc = self.mpc
        dt = mpc.dt if self.last_tick is None or tick < self.last_tick else np.clip(tick-self.last_tick,.001,mpc.dt)
        self.last_tick = tick
        station = mpc.route.update(*state[:2,0])
        x,y,h = state[:,0]
        current_gap = float(self.gaps([[x+self.axle*math.cos(h),y+self.axle*math.sin(h),h]],boxes)[0])
        self.last_gap = current_gap
        guide = self.parking_corridor(state,station,boxes,drivable,visible)
        choices = self.passage(station,boxes,speed,drivable,visible,now)
        if guide is not None:
            self.return_passage = None
        elif not choices and self.return_passage is not None:
            sign, profile = self.return_passage
            if abs(float(profile(station)))>.04:
                choices = [None] if self.oncoming_conflict else [self.return_passage]
            else:
                self.return_passage = None
        self.guide_gain.value = 0.
        self.guide_target.value = np.zeros_like(self.guide_target.value)
        if guide is not None:
            # Oncoming traffic and visibility are checked again while borrowing.
            if getattr(self,"oncoming_conflict",False):
                return np.zeros((2,1)),{},True
            length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(guide[:,:2],axis=0),axis=1))]
            d = np.diff(guide[:,:2],axis=0)
            fraction = np.clip(np.sum((state[:2,0]-guide[:-1,:2])*d,axis=1) /
                               np.maximum(1.e-10,np.sum(d*d,axis=1)),0.,1.)
            closest = np.linalg.norm(guide[:-1,:2]+fraction[:,None]*d-state[:2,0],axis=1).argmin()
            self.dock_station = length[closest]+fraction[closest]*(length[closest+1]-length[closest])
            stations = self.dock_station + np.arange(1,mpc.receding+1)*mpc.dt*speed
            sample = np.array([np.interp(stations,length,col) for col in guide.T])
            sample[2] = state[2,0]+np.arctan2(np.sin(sample[2]-state[2,0]),np.cos(sample[2]-state[2,0]))
            self.guide_gain.value = 1.
            self.guide_target.value = sample
            choices = []
        elif not choices:
            # Keep a clear final straight centred even when roadside returns
            # bias the unconstrained optimum sideways. A forward-only car
            # needs room to remove cross-track error before it reaches the goal.
            remaining = mpc.route.stations[-1] - station
            if remaining <= 6 * mpc.L:
                tail = self.sample(np.linspace(station, mpc.route.stations[-1], 24))
                body = tail.copy()
                body[:, :2] += self.axle * np.column_stack((np.cos(tail[:, 2]), np.sin(tail[:, 2])))
                if (np.ptp(tail[:, 2]) < math.radians(5)
                        and not self.overlap(body, boxes, .2) and self.on_road(body, drivable)):
                    targets = self.sample(station + np.arange(1, mpc.receding+1) * mpc.dt * speed)
                    targets[:, 2] = state[2, 0] + np.arctan2(np.sin(targets[:, 2] - state[2, 0]),
                                                             np.cos(targets[:, 2] - state[2, 0]))
                    self.guide_gain.value = 1.
                    self.guide_target.value = targets.T
        if choices==[None]:
            self.last_steer = 0.
            return np.zeros((2,1)), {}, True
        self.previous.value = [np.clip(measured,0,mpc.car_tuple.max_speed[0]),self.last_steer]
        self.delta.value = np.array(mpc.car_tuple.max_acce) * [mpc.dt,dt]
        saved = mpc.cur_vel_array.copy()
        # Limit lateral acceleration during a close pass. There is still a
        # forward solution when the temporary guard band shrinks beside a car.
        if choices:
            # Approach a pass gradually instead of clamping the speed in one tick.
            pass_speed = 2.8
            if self.threat_near is not None:
                approach = max(0.,self.threat_near-self.threat_lead-station)
                pass_cap = math.sqrt(pass_speed*pass_speed+2.*mpc.car_tuple.max_acce[0]*approach)
            else:
                pass_cap = pass_speed
            speed = min(speed, pass_cap)
            if getattr(self, "curb_speed_limit", None) is not None:
                ss = station + np.linspace(0, max(2., measured*measured/2 + 1.), 16)
                preview = self.passage_reference(ss, choices[0])
                preview[:, :2] += self.axle*np.column_stack((np.cos(preview[:, 2]), np.sin(preview[:, 2])))
                speed = min(speed, self.curb_speed_limit(preview))
        # Retry the same constrained subproblem with both steering seeds if
        # its first nominal rollout stalls. Never execute a rejected trial.
        trials = [(choice, seed, slow) for choice in choices for slow,seed in
                  ((False,choice[0]),(False,-choice[0]),(True,choice[0]))]
        if 0.02<current_gap<.15:
            speed=min(speed,.45)
        if not trials:
            # Brake and retry at parking speed if the normal rollout leaves
            # the curb on the return from a pass. The steering actuator can
            # pre-position while stationary before executing a feasible arc.
            trials = [(None,0,False),(None,1,True),(None,-1,True)]
        for choice, seed, slow in trials:
            trial_speed = min(speed,.55) if slow else speed
            self.delta.value = np.array(mpc.car_tuple.max_acce) * [1.5*mpc.dt if slow else mpc.dt, dt]
            self.constrain(station,trial_speed,choice,h)
            if seed and (choice is None or self.side != seed or seed != choice[0]):
                if hasattr(mpc, "clear_obstacle_duals"):
                    mpc.clear_obstacle_duals()
                else:
                    mpc.rda.reset()
                mpc.cur_vel_array = saved.copy()
                mpc.cur_vel_array[0] = np.maximum(.25,mpc.cur_vel_array[0])
                mpc.cur_vel_array[1,:mpc.receding//2] = .25*seed
            cmd, info = mpc.control(state,trial_speed,obstacles)
            if info.get("arrive"):
                return cmd,info,False
            cur = state.copy()
            rollout = []
            small_dt = mpc.dt/3
            for v,delta in mpc.cur_vel_array.T:
                for _ in range(3):
                    cur = mpc.motion_predict_model_acker(cur,np.array([[v],[delta]]),mpc.L,small_dt)
                    x,y,h = cur[:,0]
                    rollout.append((x+self.axle*math.cos(h),y+self.axle*math.sin(h),h))
            gaps = self.gaps(rollout,boxes)
            clears = gaps.min()>.12
            if .02<current_gap<=.15:
                clears = gaps.min()>max(.02,current_gap-.005) and gaps[-1]>=current_gap
            if (np.isfinite(rollout).all()
                    and clears
                    and self.on_road(rollout,drivable)
                    and (not choice or cmd[0,0]>.025)):
                if choice:
                    self.return_passage = choice
                self.side = choice[0] if choice else 0
                self.last_steer = float(cmd[1,0])
                info['opt_state_list'] = [np.array([x-self.axle*math.cos(h),y-self.axle*math.sin(h),h])[:,None]
                                          for x,y,h in rollout[2::3]]
                return cmd,info,False
        mpc.cur_vel_array = saved
        lookahead = np.array([station+2.])
        aim = (self.passage_reference(lookahead,choices[0])[0] if choices
               else self.sample(lookahead)[0])
        u = np.array([math.cos(h),math.sin(h)])
        direction = np.sign(np.cross(u,aim[:2]-state[:2,0]))
        self.last_steer = float(np.clip(.55*direction,self.last_steer-self.delta.value[1],
                                       self.last_steer+self.delta.value[1]))
        return np.array([[0.],[self.last_steer]]), {}, True

