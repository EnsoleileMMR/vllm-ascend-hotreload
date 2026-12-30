"""Persistent storage belongs to the Rollback tool and never runs as a policy."""
class Checkpoints:
    def __init__(self, client):
        self.client = client

    async def create(self, name, **options):
        return await self.client.call("checkpoint.create", name=name, **options)

    async def update(self, name, if_current, **options):
        return await self.client.call("checkpoint.update", name=name, if_current=if_current, **options)

    async def list(self):
        return await self.client.call("checkpoint.list")

    async def info(self, *, name=None, checkpoint_id=None):
        return await self.client.call("checkpoint.info", name=name, checkpoint_id=checkpoint_id)

    async def preflight(self, checkpoint_id=None, **options):
        return await self.restore(checkpoint_id=checkpoint_id, dry_run=True, **options)

    async def restore(self, checkpoint_id=None, **options):
        return await self.client.call("checkpoint.restore", checkpoint_id=checkpoint_id, **options)

    async def startup_spec(self, checkpoint_id):
        return await self.client.call("checkpoint.startup", checkpoint_id=checkpoint_id)

    async def release(self, *, name=None, checkpoint_id=None, **options):
        return await self.client.call("checkpoint.release", name=name, checkpoint_id=checkpoint_id, **options)
