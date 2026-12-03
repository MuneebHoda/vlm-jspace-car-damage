/* A visitor mission using either one recorded A8 prompt pair or A8 aggregates. */
const freshMission = () => ({step:0,source:'',method:'',restore:'',collateral:'',cases:[],message:''});
const missionCaseName = (entry,index) => `Case ${String(index+1).padStart(2,'0')} · A8 pilot · ${entry.prompt==='closed_v2'?'closed prompt 2':'closed prompt 1'}`;

function missionCaseOutcome(entry,method) {
  const {clean,masked}=entry.outputs, after=entry.outputs[method];
  if (!clean?.valid || !masked?.valid || !after?.valid) return null;
  const recovered = clean.labels.includes(entry.target) && !masked.labels.includes(entry.target) && after.labels.includes(entry.target);
  const added = after.labels.filter(name=>!masked.labels.includes(name)&&!entry.annotation.includes(name));
  const lost = clean.labels.filter(name=>name!==entry.target&&entry.annotation.includes(name)&&!after.labels.includes(name));
  return {recovered,added,lost,clean:clean.labels,before:masked.labels,after:after.labels};
}

function missionScene() {
  const m=lab.mission??=freshMission();
  const steps=['Inspect','Predict','Reveal','Debrief'];
  const entry=m.cases.find(c=>c.id===m.source);
  const method=xrayMethods.find(([id])=>id===m.method);
  const outcome=entry ? missionCaseOutcome(entry,m.method) : null;
  const {methods,eligible_pairs:eligible,pairs} = data.study;
  const best=[...xrayMethods].sort((a,b)=>methods[b[0]].restored-methods[a[0]].restored)[0];
  const source=entry?missionCaseName(entry,m.cases.indexOf(entry)):'A8 aggregate · evaluation cohort';
  const narrative = () => {
    if (m.step===0) return `${vehicle({target:state.region || (entry?.target??'lamp broken'),inspect:Boolean(state.region),allPins:true})}
      ${entry ? `<div class="mission-assess"><div><h3>Saved original</h3>${chips(entry.outputs.clean?.labels)}</div><div><h3>Saved masked input</h3>${chips(entry.outputs.masked?.labels)}</div></div>` :
      `<p class="mission-note">Across <b>${eligible}</b> eligible evaluation prompt pairs, the original report named the target and the masked report omitted it. The image is schematic; it is not one of the evaluated photos.</p>`}`;
    if (m.step===1) return `<div class="mission-focus"><span>MASKED ASSESSMENT</span><strong>${entry?escape(label(entry.target)):'Damage label'} omitted</strong>${icon('arrow')}<span>YOUR PREDICTION</span><strong>${entry?'Can this edit bring it back?':'Which edit restores the most reports?'}</strong></div>`;
    if (m.step===2) {
      if (entry) return outcome ? `<div class="mission-assess"><div><h3>Masked</h3>${chips(outcome.before)}</div><div><h3>${escape(method[1])}</h3>${chips(outcome.after,name=>outcome.added.includes(name)?'warn':name===entry.target&&outcome.recovered?'good':'')}</div></div><p class="mission-note"><b>${outcome.recovered?'Target recovered.':'Target not recovered.'}</b> Before/after uses the same saved image and prompt.</p>` : '<p class="mission-note">The saved response for this method was not parsed; there is no scored case outcome.</p>';
      return `<div class="measurements">${xrayMethods.map(([id,name])=>bar(name,methods[id].restored/eligible,`${methods[id].restored}/${eligible}`,id===m.method?'warm':'cool')).join('')}</div><p class="mission-note"><b>${escape(best[1])}</b> led on ${eligible} eligible evaluation pairs.</p>`;
    }
    const restoreMatch=entry ? outcome && (m.restore==='yes')===outcome.recovered : m.method===best[0];
    const collateralEffect=entry ? outcome && (outcome.added.length+outcome.lost.length>0) : methods[m.method].lost>0;
    const collateralMatch=collateralEffect===null ? null : (m.collateral==='yes')===collateralEffect;
    const check=(v)=>v===null?'Not scorable':v?'Matched':'Did not match';
    return `<div class="mission-debrief"><div><span>01 / RESTORATION PREDICTION</span><strong>${check(restoreMatch)}</strong><p>You chose ${escape(method[1])}${entry ? ` and predicted the target would ${m.restore==='yes'?'return':'stay missing'}` : ''}.</p></div>
      <div><span>02 / COLLATERAL PREDICTION</span><strong>${check(collateralMatch)}</strong><p>You predicted ${m.collateral==='yes'?'a collateral change':'no collateral change'}.</p></div></div>
      ${entry ? outcome ? `<div class="edit-strip"><span>SAVED TARGET</span>${icon('arrow')}<b>${escape(label(entry.target))}: ${outcome.recovered?'recovered':'still omitted'}</b></div>` : '' :
      `<div class="measurements">${bar(`${method[1]}: target recoveries`,methods[m.method].restored/eligible,`${methods[m.method].restored}/${eligible}`)}${bar('Assessments with collateral loss',methods[m.method].lost/pairs,`${methods[m.method].lost}/${pairs}`,'cool')}</div>`}
      ${entry ? outcome ? `<p class="mission-note"><b>${outcome.added.length}</b> new annotation-negative ${outcome.added.length===1?'label':'labels'} versus masked${outcome.added.length?` (${escape(outcome.added.map(label).join(', '))})`:''}; <b>${outcome.lost.length}</b> correct non-target ${outcome.lost.length===1?'label':'labels'} reported by the clean baseline but absent after the edit${outcome.lost.length?` (${escape(outcome.lost.map(label).join(', '))})`:''}.</p>` : '<p class="mission-note">No parsed case outcome; neither prediction was scored.</p>' :
      `<p class="mission-note"><b>${methods[m.method].lost}/${pairs}</b> assessments with ${escape(method[1])} lost a correct non-target label reported on the clean input. This denominator differs from the recovery cohort.</p>`}
      <p class="fine">Annotation-negative means not labeled, not proven absent. These are saved intervention results, not a live diagnosis.</p>`;
  };
  stage.innerHTML=`<section class="scene-body mission-canvas">${labTitle('Vehicle Intelligence / Visitor mission','Find the Missing Damage')}
    <ol class="mission-steps" aria-label="Mission progress">${steps.map((name,i)=>`<li ${i===m.step?'aria-current="step"':''}>0${i+1} · ${name}</li>`).join('')}</ol>
    <p class="mission-source">${escape(source)}</p><div class="mission-evidence" data-mission-step="${m.step}">${narrative()}</div></section>`;
  let controls='';
  if(m.step===0) controls=`<p>Compare the original assessment with what was reported after the target was masked.</p>
    ${m.cases.length?`<label for="mission-case">Evidence source</label><select id="mission-case"><option value="">Published aggregate</option>${m.cases.map((c,i)=>`<option value="${escape(c.id)}" ${c.id===m.source?'selected':''}>${missionCaseName(c,i)}</option>`).join('')}</select>`:button('mission-load','','Load saved prompt pairs')}
    <p class="fine" id="mission-status" role="status">${escape(m.message || 'Works without a local case archive.')}</p>${button('mission-next','','Make a prediction',{style:'primary'})}`;
  if(m.step===1) controls=`<p>${entry?'Choose an edit and predict whether it recovers the omitted label.':'Choose the edit you think recovers the most eligible reports.'}</p><div class="segmented">${xrayMethods.map(([id,name])=>button('mission-method',id,name,{on:id===m.method})).join('')}</div>
    ${entry ? `<div class="segmented">${['yes','no'].map(v=>button('mission-restore',v,v==='yes'?'Recovers the target':'Does not recover',{on:m.restore===v})).join('')}</div>`:''}
    <div class="action-row">${m.method&&(!entry||m.restore)?button('mission-next','','Reveal saved result',{style:'primary'}):'<p class="fine">Select your prediction to reveal the result.</p>'}</div>`;
  if(m.step===2) controls=`<p>${entry?'Did this edit add an annotation-negative label or fail to retain a correct non-target label from the clean baseline?':'Did this edit lose a correct non-target label on any assessment, compared with the clean baseline?'}</p>
    <div class="segmented">${['yes','no'].map(v=>button('mission-collateral',v,v==='yes'?'Yes, collateral change':'No collateral change',{on:m.collateral===v})).join('')}</div>
    ${m.collateral?button('mission-next','','Open your debrief',{style:'primary'}):''}`;
  if(m.step===3) controls=`<p>Restoring the target and preserving the other labels are different tests.</p><div class="action-row">${button('mission-reset','','Start a new mission',{style:'primary',symbol:'arrow'})}</div>${labNext(7,'Compare A12 direct correction')}`;
  inspector.innerHTML=`${eyebrow('Investigator’s console')}<h2>${steps[m.step]} the evidence.</h2>${controls}`;
}

async function loadMissionCases() {
  const m=lab.mission;
  $('mission-status').textContent='Checking the local replay…';
  try {
    const response=await fetch('api/evidence');
    if(!response.ok)throw Error('Replay unavailable');
    const saved=await response.json();
    if(lab.mission!==m||state.scene!==17||m.step!==0)return;
    m.cases=saved.cases.filter(c=>c.outputs.clean?.valid&&c.outputs.masked?.valid&&c.outputs.clean.labels.includes(c.target)&&!c.outputs.masked.labels.includes(c.target));
    m.message=m.cases.length?'Choose a saved prompt pair, or continue with the aggregate.':'No eligible local prompt pairs found. Use the published aggregate.';
  } catch {
    if(lab.mission!==m||state.scene!==17||m.step!==0)return;
    m.message='The local replay could not be loaded. Use the published aggregate.';
  }
  render();
}

function missionAction(action,value) {
  if(!action.startsWith('mission-'))return false;
  const m=lab.mission;
  if(action==='mission-load'){loadMissionCases();return true;}
  if(action==='mission-reset') { lab.mission=freshMission(); state.region=''; }
  if(action==='mission-method') { m.method=value; m.restore=''; }
  if(action==='mission-restore') m.restore=value;
  if(action==='mission-collateral') m.collateral=value;
  if(action==='mission-next' && (m.step===0 || m.step===1 && m.method && (!m.source || m.restore) || m.step===2 && m.collateral)) m.step+=1;
  render();
  return true;
}
