"""WebSocket utilities shared by the pilot and the local simulation views."""
import asyncio


def viser_protocol(ws, offered):
    return next((item for item in offered if item.startswith("viser-v")), None)


async def relay(left, right):
    """Forward both directions until either peer leaves, then release both readers."""
    async def forward(source, target):
        async for message in source:
            await target.send(message)

    tasks = (asyncio.create_task(forward(left, right)), asyncio.create_task(forward(right, left)))
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
