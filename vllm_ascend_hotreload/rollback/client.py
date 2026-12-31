"""Rollback and durable checkpoints for a transport providing async call()."""
class RecoveryCommands:
    @property
    def checkpoints(self):
        return Checkpoints(self)

    async def status(self):
        return await self.call("rollback.status")

    async def info(self):
        return await self.call("rollback.info")

    async def preflight(self, **options):
        return await self.call("rollback.preflight", **options)

    async def rollback(self, *, parent_id=None, **options):
        return await self.call("rollback.execute", parent_id=parent_id, **options)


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
