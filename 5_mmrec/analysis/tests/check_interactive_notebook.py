# MOD: integration check using actual Jupyter comm messages.
import json
import os
from pathlib import Path
from queue import Empty
import sys
import tempfile
import time
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / '5_mmrec/analysis/item_embedding_comparison.ipynb'
CELLS = [''.join(c['source']) for c in json.loads(NOTEBOOK.read_text())['cells'] if c['cell_type']=='code']
manager = KernelManager(ip="127.0.0.1")
manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
widgets = {}
messages = []

def receive(timeout=0.2):
    try:
        msg = client.get_iopub_msg(timeout=timeout)
    except Empty:
        return
    messages.append(msg)
    kind, body = msg['msg_type'], msg['content']
    if kind == 'comm_open':
        widgets[body['comm_id']] = body.get('data', {}).get('state', {})
    elif kind == 'comm_msg':
        widgets.setdefault(body['comm_id'], {}).update(body.get('data', {}).get('state', {}))
    elif kind == 'error':
        print('KERNEL ERROR:', body['ename'], body['evalue'], flush=True)
    return msg

def wait_for(condition, timeout=30):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            raise TimeoutError('Condition not reached; last messages: '+str(messages[-2:]))
        receive()

def send(comm_id, data):
    client.session.send(client.shell_channel.socket, 'comm_msg', {'comm_id':comm_id,'data':data})

def button(label):
    return next(key for key,state in reversed(list(widgets.items())) if state.get('description')==label)

def click(label):
    send(button(label), {'method':'custom','content':{'event':'click'}})

def stream_contains(text):
    return any(m['msg_type']=='stream' and text in m['content']['text'] for m in messages)

def html_contains(text):
    return any(text in str(s.get('value','')) for s in widgets.values())

def input_views():
    return [m for m in messages if m['msg_type']=='display_data' and 'application/vnd.jupyter.widget-view+json' in m['content']['data']]

def wait_reply(msg_id, timeout=30):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            reply=client.get_shell_msg(timeout=.2)
        except Empty:
            receive(.01)
            continue
        if reply['parent_header'].get('msg_id')==msg_id:
            assert reply['content']['status']=='ok', reply['content']
            return
    raise TimeoutError('Missing execute_reply')

with tempfile.TemporaryDirectory(prefix='m3l-notebook-test-') as runtime:
    manager.connection_file = str(Path(runtime)/'kernel.json')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', IPYTHONDIR=runtime)
    manager.start_kernel(cwd=str(ROOT), env=env)
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=30)
        first = client.execute(CELLS[0])
        wait_for(lambda: len(input_views())==1)
        queued = client.execute('print("AFTER_INPUT", QUERY_OLD_IDS)')
        end = time.monotonic()+1
        while time.monotonic()<end:
            receive()
        assert not stream_contains('AFTER_INPUT')
        search_id = button('Titolo:')
        send(search_id, {'method':'update','state':{'value':'matrix'},'buffer_paths':[]})
        click('Cerca')
        wait_for(lambda: html_contains('Ricerca:') and html_contains('matrix'))
        click('Svuota')
        click('Conferma selezione')
        wait_for(lambda: html_contains('Devi selezionare esattamente'))
        assert not stream_contains('AFTER_INPUT')
        click('Ripristina default')
        click('Conferma selezione')
        wait_for(lambda: stream_contains('AFTER_INPUT'))
        wait_reply(first)
        wait_reply(queued)
        assert len(input_views())==1
        assert not any(m['msg_type']=='error' for m in messages)
        print('PASS: a real kernel waits, processes search/clicks, rejects incomplete input, resumes queued cells; one widget view.', flush=True)
        # A second Run All creates one fresh panel and asks for confirmation again.
        previous_views = len(input_views())
        first = client.execute(CELLS[0])
        wait_for(lambda: len(input_views())==previous_views+1)
        click('Conferma selezione')
        wait_reply(first)
        print('PASS: second Run All asks again and completes after confirmation.', flush=True)
        if '--full-analysis' in sys.argv:
            for i, code in enumerate(CELLS[1:], 1):
                request = client.execute(code)
                wait_reply(request, timeout=300)
                print(f'PASS: analysis code cell {i}/{len(CELLS)-1}', flush=True)
            request=client.execute('print("EMBEDDING_SHAPES", {k: tuple(v.shape) for k,v in model_embeddings.items()}); print("ANALYSIS_ROWS", len(comparison_summary))')
            wait_reply(request)
            for m in messages:
                if m['msg_type']=='stream' and ('EMBEDDING_SHAPES' in m['content']['text'] or 'ANALYSIS_ROWS' in m['content']['text']):
                    print(m['content']['text'], flush=True)
        # Cancel the input and check that queued analysis is aborted.
        count = len(input_views())
        interrupted = client.execute(CELLS[0])
        wait_for(lambda: len(input_views()) == count + 1)
        aborted = client.execute('raise AssertionError("Cancelled analysis must not run")')
        click('Annulla')
        end = time.monotonic() + 20
        while time.monotonic() < end:
            try:
                reply = client.get_shell_msg(timeout=.2)
            except Empty:
                receive(.01)
                continue
            if reply['parent_header'].get('msg_id') == interrupted:
                assert reply['content']['status'] == 'error'
                assert reply['content']['ename'] in ('KeyboardInterrupt', 'CancelledError')
                break
        else:
            raise TimeoutError('Input cell did not stop after cancellation')
        reply = client.get_shell_msg(timeout=20)
        assert reply['parent_header'].get('msg_id') == aborted
        assert reply['content']['status'] == 'aborted'
        request = client.execute('print("RECOVERED_AFTER_CANCEL")')
        wait_reply(request)
        print('PASS: cancel stops the wait and aborts queued analysis; kernel remains usable.', flush=True)
        print('ALL CHECKS PASSED', flush=True)
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
