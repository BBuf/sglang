"""Label only the native camera output projection during isolated model profiles."""
import functools
import torch


def attach(module):
    cls=module.NomasCameraAttention
    original=cls.__init__

    @functools.wraps(original)
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        native=self.proj_keyboard.forward
        @functools.wraps(native)
        def observed(*args,**kwargs):
            with torch.profiler.record_function('Nomas camera output projection'):
                return native(*args,**kwargs)
        self.proj_keyboard.forward=observed

    cls.__init__=init
