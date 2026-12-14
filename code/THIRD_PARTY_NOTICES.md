# Third-party notices

- [DreamerV3](https://github.com/danijar/dreamerv3), Copyright (c) 2024 Danijar Hafner, MIT.
  Derived from it: the loss and the policy step in `scandreamer/agent.py`; the training loop,
  environment driver, replay saving and batch stream in `scandreamer/trainer.py`.
- [OmniDrones](https://github.com/btx0424/OmniDrones), Copyright (c) 2023 Botian Xu, Tsinghua
  University, MIT. `sim_server.py` runs on it, and `Simulator.set_dynamics` follows its
  randomization code.
- NVIDIA Isaac Sim is required but not included; NVIDIA's own license terms apply.

## MIT license of DreamerV3 and OmniDrones

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
