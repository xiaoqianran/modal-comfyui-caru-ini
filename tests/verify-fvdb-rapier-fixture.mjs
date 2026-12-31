import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import assert from 'node:assert/strict';
const base=process.argv[2], input=process.argv[3];
const imp=(p)=>import(pathToFileURL(resolve(base,p)).href);
const THREE=await imp('node_modules/three/build/three.module.js');
const {createRapierPhysicsSystem}=await imp('tests/helpers/createRapierPhysicsSystem.js');
const {ObjectStore}=await imp('modules/world/runtime/ObjectStore.js');
const {loadMesh}=await imp('modules/world/generated/GeneratedMeshLoader.js');
const {geometryToTrimeshCollider}=await imp('modules/world/generated/GeneratedWorldLoader.js');
const geometry=await loadMesh({data:new Uint8Array(readFileSync(input)),format:'glb'},'y-up',1);
geometry.computeBoundingBox();
const bounds=[geometry.boundingBox.min.toArray(),geometry.boundingBox.max.toArray()];
const expected=[[-3,-.12,-3],[3,2.4,3]];
assert(bounds.flat().every((v,i)=>Math.abs(v-expected.flat()[i])<.02),'fixture bounds wrong');
const collider=geometryToTrimeshCollider(geometry);
const manifest={id:'agent-test',type:'agent',source:{kind:'builtin'},actions:['navigate'],physics:{body:'kinematic',navigationObstacle:false,colliders:[{shape:'capsule',halfHeight:.53,radius:.32,translation:[0,.85,0]}]}};
async function trace(label,x,z,steps,pass,minExpected,maxExpected) {
  const physics=createRapierPhysicsSystem(); await physics.init();
  try{
    physics.addEnvironment([collider]);
    const object=new THREE.Group(); object.position.set(x,.02,z);object.updateMatrixWorld(true);
    const store=new ObjectStore();store.add('agent',{id:'agent',assetId:'agent',object,manifest,state:{}});
    physics.addObject('agent',manifest,object);
    for(let i=0;i<60;i++){const r=physics.moveCharacter('agent',[0,-.015,0]);assert(r.success);physics.step(1/60,store);}
    assert(Math.abs(object.position.y)<.03,label+' floor settle failed');
    for(let i=0;i<steps;i++){const r=physics.moveCharacter('agent',[0,-.01,.035]);assert(r.success);physics.step(1/60,store);}
    const result={label,pass,position:object.position.toArray(),minExpected,maxExpected,ok:object.position.z>=minExpected&&object.position.z<=maxExpected&&Math.abs(object.position.y)<.04};
    console.log(JSON.stringify(result));
    assert(result.ok,label+' sweep failed');
    return result;
  }finally{physics.dispose()}
}
const results=[];
results.push(await trace('wide gate',0,-1.5,65,true,.66,.86));
results.push(await trace('wall',.9,-1.5,65,false,-.60,-.30));
results.push(await trace('narrow gate',0,.75,60,false,.95,1.44-Math.sqrt(.32**2-.25**2)+.005));
console.log(JSON.stringify({bounds,vertices:collider.vertices.length/3,faces:collider.indices.length/3,results}));
geometry.dispose();
