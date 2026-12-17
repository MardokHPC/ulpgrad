// examples/minimal.cpp: the block README.md quotes, compiled by CI on every host job.
#include <cstdio>

#include <ulpgrad/exp.h>
#include <ulpgrad/gelu.h>

int main() {
    const float x = 0.5f;
    std::printf("exp(0.5) = %.9g\ngelu_tanh(0.5) = %.9g\n",
                static_cast<double>(ulpgrad::exp(x)),
                static_cast<double>(ulpgrad::gelu_tanh(x)));
    return 0;
}
