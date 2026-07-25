import asyncio
import websockets
import json

async def main():
    try:
        async with websockets.connect('ws://localhost:8000/ws') as ws:
            await ws.send(json.dumps({'type':'start_scenario'}))
            async for msg in ws:
                data = json.loads(msg)
                event = data.get("event_type")
                t = data.get("sim_time")
                if event == "vehicle_positions":
                    vehs = data.get("vehicles", [])
                    print(f"T={t}: {[v['vehicle_id'] + ' ' + v['state'] + ' lat:' + str(v['lat']) for v in vehs]}")
                else:
                    print(f"T={t}: {event}")
                if t and t > 32:
                    break
    except Exception as e:
        print(f"Error: {e}")

asyncio.run(main())
