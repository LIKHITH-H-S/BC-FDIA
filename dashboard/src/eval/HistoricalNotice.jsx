// The notice that marks this surface as the earlier architecture's evaluation, and the way out of it.
//
// It lives in its own component rather than in App.jsx because App.jsx carries exactly one link, back to
// the main dashboard, and that shell is covered by its own contract. Nothing here is a navigation entry
// between evaluation sections: there are no other sections, and this adds none. It renders no figure and
// holds no value of its own.
import React from 'react'

export default function HistoricalNotice() {
  return (
    <div className="other">
      <a href="/final.html">View Final Experimental Evaluation &rarr;</a>
      <div className="note" style={{ marginTop: '.4rem' }}>
        The figures on this page come from the project&rsquo;s earlier experiment. Its final results
        are the frozen 312-configuration experiment on the finalized architecture.
      </div>
    </div>
  )
}
