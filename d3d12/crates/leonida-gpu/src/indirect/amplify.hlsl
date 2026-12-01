// The amplification stage the host puts in front of the title's mesh pipelines (amplify.rs,
// LEONIDA_MESH_AMPLIFY). One thread a draw reads the indirect execution's record where the title's
// passes left it and launches its groups as the batched clamp bounds a mesh record (batch.rs): X
// alone, Y and Z as 1, none past 65,535. It writes nothing (amplify.rs says why).
//
// dxc -T as_6_6 -E main -Fo amplify.cso amplify.hlsl
// (the root signature is the pipeline's: t0 in space 2 is the root view the host appends to it)

ByteAddressBuffer record : register(t0, space2);

// What every translated mesh shader declares with the switch (MESH_PAYLOAD_BYTES), and never reads.
struct Payload {
    uint unused;
};
groupshared Payload payload;

[numthreads(1, 1, 1)]
void main() {
    uint x = record.Load(0);
    if (x > 65535u) {
        x = 0u;
    }
    payload.unused = 0u;
    DispatchMesh(x, 1u, 1u, payload);
}
