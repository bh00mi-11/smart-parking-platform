from fastapi import WebSocket


class Manager:
    def __init__(self):
        self.clients: list[tuple[WebSocket, str | None]] = []

    async def connect(self, ws: WebSocket, zone_id: str | None):
        await ws.accept()
        self.clients.append((ws, zone_id))

    def drop(self, ws: WebSocket):
        self.clients = [c for c in self.clients if c[0] is not ws]

    async def broadcast(self, payload: dict):
        for ws, zid in list(self.clients):
            if zid and zid != payload.get("zone_id"):
                continue
            try:
                await ws.send_json(payload)
            except Exception:
                self.drop(ws)


manager = Manager()
