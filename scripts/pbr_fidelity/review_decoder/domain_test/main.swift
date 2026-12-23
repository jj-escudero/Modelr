import Foundation
import MLX

// Multiple components, poses and channels: protected MR must not inherit the
// albedo mask. This oracle calculates expected values scalar-by-scalar.
let shape=[1,2,2,2,3,4], count=96
let parent=(0..<count).map{Float($0-47)/17}
let learned=(0..<count).map{Float(17-$0)/11}
let gaussian=(0..<count).map{sin(Float($0)+0.4)}
let weights:[Float]=[0,0.5,1,1,0,0.5,0.5,1,0,0,1,0.5]+Array(repeating:0,count:12)
let mask=MLXArray(weights,[1,2,2,2,3,1])
for s:Float in [2.6048555,0.8,0.3,0] {
 for sign:Float in [-1,1] {
  let z=gaussian.map{$0*sign}, a=1/sqrt(1+s*s)
  let result=PhysicalEditDomain.constrain(MLXArray(learned,shape),clean:MLXArray(parent,shape),noise:MLXArray(z,shape),sigma:s,mask:mask).asArray(Float.self)
  for i in 0..<count {
   let w=weights[i/4], ref=s==0 ? parent[i] : a*parent[i]+(a*s)*z[i]
   let expected=(1-w)*ref+w*learned[i]
   precondition(abs(result[i]-expected)<2e-6)
   if w==1 || (w==0 && s==0){precondition(result[i].bitPattern==(w==1 ? learned[i] : parent[i]).bitPattern)}
  }
 }
}
print("PASS: 768 scalar checks; protected final albedo and all final MR bit-exact")
