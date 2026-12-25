#include "visibility_weights.h"
#include <cassert>
#include <cmath>
int main(){
 trellis::Mesh m;
 // Parallel planes along Z, both broad enough to occlude the central ray.
 m.verts={-.4f,-.4f,0, .4f,-.4f,0, 0,.4f,0, -.4f,-.4f,.2f, .4f,-.4f,.2f, 0,.4f,.2f};
 m.faces={0,1,2,3,4,5};
 auto b=trellis::TriBvh::build(m.verts.data(),m.V(),m.faces.data(),m.F());
 assert(!step2::visible(b,m,0,{0,0,0},{0,0,1}));
 assert(step2::visible(b,m,1,{0,0,.2f},{0,0,1}));
 assert(step2::visible(b,m,0,{0,0,0},{0,0,-1}));
 trellis::Mesh plane=m;plane.faces.resize(3);plane.verts.resize(9);
 trellis::ShapeLatent enc;enc.grid=2;enc.coords={{1,1,1}};enc.fine_coords={{17,17,16},{20,20,16}};
 std::vector<trellis::ViewSpec> views={{"top",0,90},{"bottom",0,-90}};
 std::vector<float> radial={.5,.5}; auto w=step2::visible_weights(plane,enc,views,{},radial);
 assert(std::abs(w[0]+w[1]-1)<1e-6);assert(w[0]>.94&&w[1]<.06);
 puts("visibility/ray/normalized weights PASS");
}
