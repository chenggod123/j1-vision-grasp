"""Offline tests only. No import of robot controller or hardware interface."""
import json
from live_bridge import Publisher, receiver


def test():
    events=[]
    p=Publisher(lambda b:events.append(json.loads(b)))
    log={'cycle':1,'status':'CONNECTING','target_xy_mm':[161.38,2.79], 'stage_readback':{}}
    p.observe('cycle1', log)
    assert events[-1]['pose'] is None
    log['initial_prad']={i:1500 for i in range(6)}
    p.observe('cycle1',log)
    assert events[-1]['kind']=='readback'
    log.update(status='HIGH_APPROACH',last_attempted_stage='HIGH_APPROACH',last_attempted_step=1,last_attempted_pose_us={i:1600 for i in range(6)})
    p.observe('cycle1',log)
    assert not any(e['kind']=='command' for e in events)
    log.update(sent_batches=1,last_completed_stage='HIGH_APPROACH',last_completed_step=1)
    p.observe('cycle1',log)
    assert events[-1]['pose']==[1600]*6
    log['stage_readback']['HIGH_APPROACH']={'PRAD':{i:1580 for i in range(6)}}
    p.observe('cycle1',log)
    assert events[-1]['pose']==[1580]*6
    log.update(last_attempted_stage='LIFT',last_attempted_step=1,last_attempted_pose_us={i:1620 for i in range(5)},sent_batches=2,last_completed_stage='LIFT',last_completed_step=1)
    p.observe('cycle1',log)
    assert events[-1]['pose']==[1620]*5+[1580]
    assert events[-1]['command']==[1620]*5+[1600]
    assert events[-1]['prad']==[1580]*6
    log.update(last_attempted_step=2,last_attempted_pose_us={0:1700})
    p.observe('cycle1',log)
    assert events[-1]['pose'][0]==1620  # unsent target never displayed
    log.update(status='STOPPED_OR_FAILED',stop_reason='test limit')
    p.observe('cycle1',log)
    assert events[-1]['status']=='STOPPED_OR_FAILED'
    p.observe('cycle2',{'cycle':2,'status':'CONNECTING','target_xy_mm':[166, -27]})
    assert events[-1]['cycle']==2 and events[-1]['pose'] is None
    assert len({e['seq'] for e in events})==len(events)
    p.finish()
    assert events[-1]['status']=='SESSION_ENDED'
    # Real localhost datagram round-trip; no serial interfaces involved.
    sock=receiver();sock.settimeout(1)
    try:
        pub=Publisher();pub.emit('state');raw,_=sock.recvfrom(8192)
        assert json.loads(raw)['session']==pub.session
        pub.finish()
    finally:sock.close()
    print('[PASS] command/readback/hold/unsent/failure/new cycle/UDP loopback')

def test_task():
    events=[]
    p=Publisher(lambda b:events.append(json.loads(b)))
    log={'cycle':1,'status':'CONNECTING','target_xy_mm':[168.82,-4.68]}
    p.observe('a',log)
    assert events[-1]['target_source']=='TRIGGER'
    log.update(initial_prad={i:1500 for i in range(6)},target_xy_mm=[161.38,2.79])
    p.observe('a',log)
    assert events[-1]['target']==[161.38,2.79] and events[-1]['target_source']=='LOCKED'
    log.update(status='READY_TO_PICK',high_approach_plan={'commands':35},after_high_approach_prad={i:1500 for i in range(6)},plan={
        'xy_drop_nominal_mm':[-2.79,161.38], 'pick_z_mm':40,'place_z_mm':55,
        'segments':{'DESCEND_TO_40':[{'pose':{i:1510 for i in range(6)},'duration_ms':120}],
                    'RETURN_HOME':[{'pose':{i:1500 for i in range(6)},'duration_ms':120}]}})
    p.observe('a',log)
    packet=events[-1];plan=packet['task_plan']
    assert plan['drop']==[-2.79,161.38] and plan['batches']==2 and plan['approach_batches']==35
    assert plan['duration_ms']==240 and plan['poses']==[[1500]*6,[1510]*6,[1500]*6]
    p.observe('b',{'cycle':2,'status':'CONNECTING','target_xy_mm':[166.67,-27.86]})
    assert events[-1]['target']==[166.67,-27.86] and events[-1]['task_plan'] is None
    p.observe('c',{'cycle':3,'status':'CONNECTING','target_xy_mm':[191.33,40.74]})
    p.observe('c',{'cycle':3,'status':'STOPPED_OR_FAILED','target_xy_mm':[191.33,40.74], 'initial_prad':{i:1500 for i in range(6)},'stop_reason':'limit'})
    assert events[-1]['target_source']=='TRIGGER' and events[-1]['task_plan'] is None
    print('[PASS] trigger / locked XY / actual plan / next cycle reset / rejected target')

if __name__=='__main__':
    test()
    test_task()



def test_write_isolation():
    from run_live import write_with_retry, install_hooks, RETRY_DELAYS
    from types import SimpleNamespace
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import ast
    calls=[]
    def transient(base,path,log):
        calls.append('write')
        if len(calls)<=2:
            raise PermissionError(13,'temporary sharing conflict')
        path.write_text(json.dumps(log))
    def permanent(base,path,log):
        raise PermissionError(13,'persistent sharing conflict')
    with TemporaryDirectory() as root:
        path=Path(root)/'cycle.json'
        delays=[]
        write_with_retry(transient,None,path,{'x':1},sleep=delays.append)
        assert json.loads(path.read_text())=={'x':1} and len(calls)==3
        assert delays==list(RETRY_DELAYS[:2])
        delays=[]
        try:
            write_with_retry(permanent,None,path,{'x':2},sleep=delays.append)
        except PermissionError:
            pass
        else:
            raise AssertionError('persistent failure must stop controller')
        assert delays==list(RETRY_DELAYS) and json.loads(path.read_text())=={'x':1}
        # A failing display publisher must never make a good log write fail.
        def emit_fail(*args):raise RuntimeError('display failed')
        controller=SimpleNamespace(write_log=lambda b,p,l:p.write_text(json.dumps(l)),load_existing=lambda:(None,SimpleNamespace(TOOL_PITCH_DEG=-64.0)))
        install_hooks(controller,SimpleNamespace(observe=emit_fail),-62)
        assert controller.load_existing()[1].TOOL_PITCH_DEG==-62
        controller.write_log(None,path,{'x':3})
        assert json.loads(path.read_text())=={'x':3}
        # The Studio must not read controller log files directly; telemetry is UDP-only.
    source=Path(__file__).with_name('studio.py').read_text(encoding='utf-8')
    ast.parse(source)
    assert 'TaskLog' not in source and 'self.task_log' not in source
    print('[PASS] transient write recovery / persistent failure blocks / telemetry isolation / no live log reader')

if __name__=='__main__':
    test_write_isolation()
