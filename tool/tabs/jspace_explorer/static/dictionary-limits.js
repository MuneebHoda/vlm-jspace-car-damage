/* Museum demonstrations of non-uniqueness and span, not Qwen measurements. */
const spanNames = ['Amber A','Blue B','Green C'];
const spanColors = ['#a54b19','#245e96','#187060'];

function dictionaryLimitsScene() {
  const mode = lab.spanMode ?? 'ambiguity';
  stage.innerHTML = `<section class="scene-body lab-paper span-canvas">${labTitle('Laboratory / Dictionary experiments', mode==='plane'?'Can you reach outside the plane?':'Different directions. Same result.', mode==='plane'?'Turn the camera, then try to reconstruct a target that rises above the available directions.':'Switch the coefficients. The directions change; the arrow they add up to does not.')}
    <div id="span-plot"></div><div id="span-result" class="span-result"></div></section>`;
  inspector.innerHTML = `${eyebrow('Try the mathematics')}<h2>${mode==='plane'?'A missing dimension':'An overcomplete dictionary'}</h2>
    <div class="segmented">${button('span-mode','ambiguity','Multiple exact fits',{on:mode==='ambiguity'})}${button('span-mode','plane','Missing dimension',{on:mode==='plane'})}</div>
    ${mode==='ambiguity'? `<p>Three available directions in two dimensions. Compare distinct supports for the same target.</p><div class="span-choices">${['One direction','Two directions','Three, with subtraction'].map((name,k)=>button('span-fit',k,name,{on:(lab.spanFit??0)===k})).join('')}</div>` : `
      ${labRange('span-z','Target height z',lab.spanZ??1.25,0,2.5,.05)}
      ${[0,1,2].map(k=>labRange(`span-c${k}`,`${spanNames[k]} coefficient`,(lab.spanCoeff??[.4,.4,0])[k],-2,2,.05)).join('')}
      ${labRange('span-turn','Rotate left / right',lab.spanTurn??30,-180,180,5)}
      ${labRange('span-tilt','Tilt the camera',lab.spanTilt??32,10,75,1)}
      ${button('span-project','','Fit the plane exactly',{style:'primary'})}`}
    <details class="technical-detail"><summary>What does A10 tell us?</summary><p class="fine">A10 measured behavioral effects of a fitted compact component and its remainder. The remainder need not be orthogonal, and the study does not prove the full J-Space dictionary lacks a span direction. <a href="report/a10" target="_blank" rel="noopener">Read the recorded comparison</a></p></details>
    ${labNext(15,'Read the evidence and limits')}`;
  updateDictionaryLimits();
}

function updateDictionaryLimits() {
  const plot = $('span-plot'), result = $('span-result');
  const precision = (xs)=>tuple(xs,2);
  const arrow = (a,b,color,dashed=false) => `<path d="M${a.join(' ')}L${b.join(' ')}" stroke="${color}" stroke-width="4" ${dashed?'stroke-dasharray="7 6"':''}/><circle cx="${b[0]}" cy="${b[1]}" r="4" fill="${color}"/>`;
  if (lab.spanMode !== 'plane') {
    const d = JSpaceMath.ambiguity(lab.spanFit??0);
    const xy = ([x,y])=>[240+240*x,365-190*y];
    let subtotal=[0,0];
    const chain=d.coefficients.map((c,k)=>{
      const prev=subtotal;
      subtotal=prev.map((v,j)=>v+c*d.atoms[k][j]);
      return c ? arrow(xy(prev),xy(subtotal),spanColors[k],true) : '';
    }).join('');
    plot.innerHTML=`<svg class="span-svg" viewBox="0 0 840 430" role="img" aria-label="Colored dictionary directions and weighted path all reaching the same target">
      <path d="M70 365H778M240 406V34M70 270H778M70 175H778M70 80H778M120 34V406M360 34V406M480 34V406M600 34V406" class="span-grid"/>
      ${arrow(xy([0,0]),xy(d.target),'#182d41')}${chain}<circle cx="480" cy="175" r="9" fill="none" stroke="#182d41" stroke-width="2"/>
      <text x="496" y="168">Target ${precision(d.target)}</text><text x="248" y="399">Origin</text></svg>`;
    result.innerHTML=`<div class="span-legend">${d.atoms.map((atom,k)=>`<span style="--legend:${spanColors[k]}">${spanNames[k]} ${precision(atom)} × ${val(d.coefficients[k])}</span>`).join('')}</div>
      <p><b>${d.support} active ${d.support===1?'direction':'directions'}</b> · sum ${precision(d.approx)} · reconstruction error ${percent(d.relative,1)}.</p>`;
    return;
  }
  const target = [1.2,.8,lab.spanZ??1.25];
  const d = JSpaceMath.planarFit(target,lab.spanCoeff??[.4,.4,0]);
  const yaw=(lab.spanTurn??30)*Math.PI/180, tilt=(lab.spanTilt??32)*Math.PI/180;
  const scale=200/Math.max(4.2,Math.hypot(...d.approx),Math.abs(Math.sin(tilt))*Math.SQRT2*4);
  const project=([x,y,z])=>[420+scale*(x*Math.cos(yaw)-y*Math.sin(yaw)),267+scale*((x*Math.sin(yaw)+y*Math.cos(yaw))*Math.sin(tilt)-z*Math.cos(tilt))];
  const P=project([0,0,0]), foot=project([target[0],target[1],0]), top=project(target), approx=project(d.approx);
  const edge = (a,b)=>`M${project(a).join(' ')}L${project(b).join(' ')}`;
  const frame = [[-4,-4,0],[4,-4,0],[4,4,0],[-4,4,0]].map(p=>project(p).join(',')).join(' ');
  const grid = [-3,-2,-1,0,1,2,3].map(k=>edge([k,-4,0],[k,4,0])+edge([-4,k,0],[4,k,0])).join('');
  plot.innerHTML=`<svg class="span-svg plane-svg" viewBox="0 0 840 480" role="img" aria-label="Rotatable projection of a flat dictionary plane, a target above it, a reconstruction on it, and the residual">
    <polygon points="${frame}" fill="#dbe8e8" opacity=".72"/><path class="span-grid" d="${grid}"/>
    ${[[1,0,0],[0,1,0],[1,1,0]].map((v,k)=>arrow(P,project(v),spanColors[k])).join('')}
    ${arrow(P,approx,'#187060')}${arrow(P,top,'#182d41')}${arrow(approx,top,'#a73145',true)}
    <path d="M${foot.join(' ')}L${top.join(' ')}" stroke="#98233a" stroke-width="3"/>
    <text x="${top[0]+12}" y="${top[1]-8}">Target</text><text x="${approx[0]+10}" y="${approx[1]+22}">Fit</text>
    <text x="30" y="446">GREEN: FIT · RED: REMAINDER · RED SOLID: IRREDUCIBLE HEIGHT</text></svg>`;
  result.innerHTML=`<p><b>Reconstruction</b> ${precision(d.approx)} · <b>remainder</b> ${precision(d.residual)}</p>
    <p><b>L2 error ${val(d.error)}</b> · best possible error in the plane <strong>${val(d.floor)}</strong>.</p>`;
}

function spanAction(action,value) {
  if (!action.startsWith('span-')) return false;
  if (action==='span-mode') lab.spanMode=value;
  if (action==='span-fit') lab.spanFit=Number(value);
  if (action==='span-project') lab.spanCoeff=[1.2,.8,0];
  render();
  return true;
}

function spanInput(input) {
  if (!input.id.startsWith('span-') || !input.matches('input[type=range]')) return false;
  const v=Number(input.value);
  if (input.id==='span-z') lab.spanZ=v;
  else if (input.id==='span-turn') lab.spanTurn=v;
  else if (input.id==='span-tilt') lab.spanTilt=v;
  else (lab.spanCoeff??=[.4,.4,0])[Number(input.id.at(-1))]=v;
  $(`out-${input.id}`).value=val(v);
  updateDictionaryLimits();
  return true;
}
