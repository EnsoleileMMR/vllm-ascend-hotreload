"""Verifier commands for a transport providing protocol and async call()."""
from ..contracts.messages import Invalid


class VerificationCommands:
    async def _selected(self, op, checks, **options):
        if checks is not None:
            options["checks"] = list(checks)
        if self.protocol == 3:
            from .v3.selection import pack
            op, options = pack(op, options)
        elif checks is None or any(options.get(k) is not None for k in (
                "binding", "execution", "parameters", "graph", "output", "performance",
                "resources", "recovery", "from_request", "compare_to")):
            raise Invalid("named observations require protocol=3", "UNSUPPORTED_PROTOCOL")
        return await self.call(op, **options)

    async def collect(self, checks=None, *, tx_id=None, inputs=None, baseline_id=None,
                      binding=False, execution=False, parameters=None, graph=None, output=None,
                      performance=None, resources=False, recovery=None, from_request=None, **options):
        selection = dict(binding=binding, execution=execution, parameters=parameters, graph=graph,
                         output=output, performance=performance, resources=resources,
                         recovery=recovery, from_request=from_request)
        return await self._selected("collect", checks, tx_id=tx_id, inputs=inputs, baseline_id=baseline_id,
                                    **{k: v for k, v in selection.items() if v is not None and v is not False},
                                    **options)

    async def baseline(self, plan_id=None, inputs=None, **options):
        return await self.call("baseline", plan_id=plan_id, inputs=inputs, **options)

    async def arm(self, checks=None, *, graph=None, parameters=None, **options):
        return await self._selected("arm", checks, graph=graph, parameters=parameters, **options)

    async def import_reference(self, checkpoint_id, reference_id, **options):
        return await self.call("import_reference", checkpoint_id=checkpoint_id, reference_id=reference_id, **options)

    async def recorded(self, evidence_id, checks=None, *, compare_to=None, **options):
        return await self._selected("recorded", checks, evidence_id=evidence_id, compare_to=compare_to, **options)

    async def last(self, *, detail=False):
        return await self.call("last", detail=detail)
