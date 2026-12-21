//! Offline Blackout benchmark replay. Observation filtering is strictly by arrival step.
use serde::Serialize;
use std::{collections::{HashMap,HashSet},path::Path};

#[derive(Debug,Clone,Serialize)] pub struct BlackoutResult { pub disclaimer:&'static str,pub protocol:&'static str,pub scenarios:Vec<ScenarioResult> }
#[derive(Debug,Clone,Serialize)] pub struct ScenarioResult { pub scenario_id:String,pub split:String,pub checkpoints:Vec<CheckpointResult> }
#[derive(Debug,Clone,Serialize)] pub struct CheckpointResult { pub cutoff_step:u32,pub cutoff_minute:u32,pub available_thermal_packets:usize,pub available_weather_packets:usize,pub available_sources:usize,pub horizons:Vec<HorizonResult>,pub predictions:Vec<CellPrediction> }
#[derive(Debug,Clone,Serialize)] pub struct CellPrediction { pub cell_id:String,pub active_probability:f64,pub cumulative_affected_probability:f64,pub new_spread_30m_probability:f64,pub new_spread_60m_probability:f64 }
#[derive(Debug,Clone,Serialize)] pub struct HorizonResult { pub horizon_min:u32,pub horizon_steps:u32,pub active_burning:BinaryMetrics,pub cumulative_affected:BinaryMetrics,pub new_spread:BinaryMetrics,pub brier_active:f64 }
#[derive(Debug,Clone,Serialize,Default)] pub struct BinaryMetrics { pub evaluated_cells:usize,pub precision:f64,pub recall:f64,pub f1:f64,pub accuracy:f64,pub positives:usize,pub predicted_positive:usize }
#[derive(Clone)] struct Thermal { scenario:String,source:String,available:u32,cell:usize,value:f64,quality:f64 }
#[derive(Clone)] struct Weather { scenario:String,source:String,available:u32,wind:f64,humidity:f64,from_deg:f64 }
#[derive(Clone,Copy)] struct Truth { burning:bool,affected:bool,new3:bool,new6:bool,burnable:bool }

fn csv(path:&Path)->Result<Vec<HashMap<String,String>>,String>{ let raw=std::fs::read_to_string(path).map_err(|e|format!("{}: {e}",path.display()))?; let mut lines=raw.lines(); let heads:Vec<_>=lines.next().ok_or("empty CSV")?.split(',').map(str::to_owned).collect(); Ok(lines.filter(|l|!l.trim().is_empty()).map(|l|{let f:Vec<_>=l.split(',').collect();heads.iter().enumerate().map(|(i,h)|(h.clone(),f.get(i).unwrap_or(&"").trim_matches('"').to_owned())).collect()}).collect()) }
fn get<'a>(r:&'a HashMap<String,String>,k:&str)->Result<&'a str,String>{r.get(k).map(String::as_str).ok_or_else(||format!("missing {k}"))}
fn n(r:&HashMap<String,String>,k:&str)->Result<f64,String>{get(r,k)?.parse().map_err(|_|format!("invalid {k}"))}
fn s(r:&HashMap<String,String>,k:&str)->Result<u32,String>{Ok(n(r,k)? as u32)}
fn c(r:&HashMap<String,String>,k:&str)->Result<usize,String>{let x=get(r,k)?.strip_prefix('C').ok_or("invalid cell id")?.parse::<usize>().map_err(|_|"invalid cell id")?;if x<4096{Ok(x)}else{Err("cell id outside grid".into())}}
fn b(r:&HashMap<String,String>,k:&str)->Result<bool,String>{Ok(n(r,k)? >= 0.5)}
fn score(rows:&[(f64,bool)])->BinaryMetrics{let(mut tp,mut fp,mut tn,mut fn_)=(0,0,0,0);for(p,y)in rows{match(*p>=0.5,*y){(true,true)=>tp+=1,(true,false)=>fp+=1,(false,true)=>fn_+=1,(false,false)=>tn+=1}}let pr=tp as f64/(tp+fp).max(1)as f64;let re=tp as f64/(tp+fn_).max(1)as f64;BinaryMetrics{evaluated_cells:rows.len(),precision:pr,recall:re,f1:if pr+re>0.0{2.0*pr*re/(pr+re)}else{0.0},accuracy:(tp+tn)as f64/rows.len().max(1)as f64,positives:tp+fn_,predicted_positive:tp+fp}}

pub fn evaluate(dir:&Path)->Result<BlackoutResult,String>{
 let catalog=csv(&dir.join("scenario_catalog.csv"))?;let cps=csv(&dir.join("checkpoints.csv"))?;let tr=csv(&dir.join("thermal_packets.csv"))?;let wr=csv(&dir.join("weather_packets.csv"))?;let truths=csv(&dir.join("calibration_truth.csv"))?;
 let thermal:Vec<Thermal>=tr.iter().map(|r|{let unit=get(r,"thermal_unit")?.to_lowercase();let v=n(r,"thermal_value")?;Ok(Thermal{scenario:get(r,"scenario_id")?.into(),source:get(r,"source_id")?.into(),available:s(r,"available_step")?,cell:c(r,"cell_id")?,value:(if unit.contains("pct"){v/100.0}else{v}).clamp(0.0,1.0),quality:n(r,"quality_hint")?.clamp(0.0,1.0)})}).collect::<Result<_,String>>()?;
 let weather:Vec<Weather>=wr.iter().map(|r|{let mut w=n(r,"wind_speed")?;if get(r,"speed_unit")?.eq_ignore_ascii_case("m/s"){w*=3.6;}Ok(Weather{scenario:get(r,"scenario_id")?.into(),source:get(r,"station_id")?.into(),available:s(r,"available_step")?,wind:w,humidity:(n(r,"humidity_pct")?/100.0).clamp(0.0,1.0),from_deg:n(r,"wind_from_deg")?})}).collect::<Result<_,String>>()?;
 let mut truth=HashMap::new();for r in truths{truth.insert((get(&r,"scenario_id")?.to_owned(),s(&r,"cutoff_step")?,c(&r,"cell_id")?),Truth{burning:b(&r,"burning_now")?,affected:b(&r,"affected_now")?,new3:b(&r,"new_affected_3")?,new6:b(&r,"new_affected_6")?,burnable:b(&r,"burnable")?});}
 let mut scenarios=Vec::new();for row in catalog{let id=get(&row,"scenario_id")?.to_owned();let split=get(&row,"split")?.to_owned();let mut sr=ScenarioResult{scenario_id:id.clone(),split:split.clone(),checkpoints:Vec::new()};
  for cp in cps.iter().filter(|r|get(r,"scenario_id").ok()==Some(id.as_str())){let cutoff=s(cp,"cutoff_step")?;let ts:Vec<_>=thermal.iter().filter(|p|p.scenario==id&&p.available<=cutoff).collect();let ws:Vec<_>=weather.iter().filter(|p|p.scenario==id&&p.available<=cutoff).collect();let mut sources=HashSet::new();for p in &ts{sources.insert(p.source.clone());}for p in &ws{sources.insert(p.source.clone());}
   let mut observed=vec![None::<(f64,f64)>;4096];for p in ts.iter(){let z=p.value*p.quality;if observed[p.cell].map(|x|z>x.1).unwrap_or(true){observed[p.cell]=Some((p.value,p.quality));}}
   let newest=ws.iter().max_by_key(|w|w.available);let(wind,humidity,from)=newest.map(|w|(w.wind,w.humidity,w.from_deg)).unwrap_or((0.0,0.5,0.0));let rad=(from+180.0).to_radians();let mut predictions=Vec::new();let mut metric_rows=[Vec::new(),Vec::new()];let mut brier=0.0;let mut bn=0;
   // A disclosed heuristic baseline maps current thermal confidence and available weather to probabilities.
   // It intentionally does not use calibration or blind truth in inference.
   for i in 0..4096{let(v,q)=observed[i].unwrap_or((0.0,0.0));let dx=(i%64)as f64-(2015%64)as f64;let dy=(i/64)as f64-(2015/64)as f64;let d=(dx*dx+dy*dy).sqrt();let wind_toward=if d>0.0{((dx*rad.cos()+dy*rad.sin())/d).clamp(-1.0,1.0)}else{0.0};let p=(0.08+0.72*v*q+0.10*(wind/60.0).clamp(0.0,1.0)+0.05*wind_toward.max(0.0)+0.05*(1.0-humidity)).clamp(0.01,0.99);let p30=(p*1.15).clamp(0.01,0.99);let p60=(p*1.30).clamp(0.01,0.99);predictions.push(CellPrediction{cell_id:format!("C{i:04}"),active_probability:p,cumulative_affected_probability:p.max(p30),new_spread_30m_probability:p30,new_spread_60m_probability:p60});
    if split=="calibration"{if let Some(t)=truth.get(&(id.clone(),cutoff,i)){if t.burnable{metric_rows[0].push((p,t.burning));metric_rows[1].push((p30,t.affected));let _=t.new3;let _=t.new6;brier+=(p-if t.burning{1.0}else{0.0}).powi(2);bn+=1;}}}
   }
   let mut horizons=Vec::new();for(mins,h)in[(30,s(cp,"forecast_horizon_steps_1")?),(60,s(cp,"forecast_horizon_steps_2")?)]{if split=="calibration"{let mut new_rows=Vec::new();for i in 0..4096{if let Some(t)=truth.get(&(id.clone(),cutoff,i)){if t.burnable{new_rows.push((if mins==30{predictions[i].new_spread_30m_probability}else{predictions[i].new_spread_60m_probability},if mins==30{t.new3}else{t.new6}));}}}horizons.push(HorizonResult{horizon_min:mins,horizon_steps:h,active_burning:score(&metric_rows[0]),cumulative_affected:score(&metric_rows[1]),new_spread:score(&new_rows),brier_active:brier/bn.max(1)as f64});}}
   sr.checkpoints.push(CheckpointResult{cutoff_step:cutoff,cutoff_minute:s(cp,"cutoff_minute")?,available_thermal_packets:ts.len(),available_weather_packets:ws.len(),available_sources:sources.len(),horizons,predictions});
  }scenarios.push(sr);
 }
 Ok(BlackoutResult{disclaimer:"Synthetic benchmark only; not calibrated or for operational firefighting.",protocol:"Packets filtered only by available_step <= cutoff_step; event_step is not used to admit observations. CAL01 labels are used for development metrics only. BLIND01/BLIND02 prediction probabilities are exported with no blind scores because blind truth is not supplied. Heuristic baseline, threshold 0.5.",scenarios})
}
