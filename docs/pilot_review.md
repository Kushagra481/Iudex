# Pilot review: 5 of 20 simulated calls

Synthetic calls from `data/pilot.jsonl` (simulator after the caller fixes). Read each as a rater would first; the
simulator details are folded away so they don't bias you. Question for the human gate: **do these read like real
calls?**

## Call 1

**Caller:** Hello, yaaru pesuranga? Enna matter?  
**Agent:** Hello, naan Priya, Sunrise Multispeciality Clinic-la irundhu pesuren. Unga annual health check-up date fix pannalamnu koopten.  
**Caller:** Enna check-up? Neenga matlab edha pathi hello pesureenga nu puriyala.  
**Agent:** Sorry for the confusion, sir. Unga annual health check-up-kaga call panren. Indha week illa next week-la edhavadhu oru naal ungalukku set aaguma?  
**Caller:** Saturday morning kooda vandha set aagum, enna time nu solreengala?  
**Agent:** Super sir, Saturday morning 9 am slot free-ah iruku. Indha time ungalukku okay-va?  
**Caller:** 9 am okay thaan, aana andha time-la romba crowd irukkuma?  
**Agent:** Adhu onnum problem illa sir, 9 am-ku appointment irundha seekrame mudichidalam. Unga peru sollunga, booking confirm pannidalam.  
**Caller:** Per-ah? Ungalukku theriyadha enna name nu?  
**Agent:** Sorry sir, system-la files update aagitu iruku, adhan unga perai confirm pannikiren. Unga full name-ah onnu sollunga please.  
**Caller:** Enna, ungalukku en name theriyadha? Neenga thaan call panreengale!  
**Agent:** Sorry sir, system error-ala per display aagala, adhan ketten. Unga perai onnu sollunga, naan confirm panniduren.  
**Caller:** System error-nu solli time waste panreengale, ungalukku name kooda theriyala epdi booking confirm pannuvinga?  
**Agent:** Enakku theriyala nu illa sir, confirmation-kaga dhaan ketten. Unga perai sonningana, naan udane booking-ah mudichidalam.  
**Caller:** En name ungalukku theriyala na, naan epdi booking confirm panna solluveenga? Romba thappa irukku idhu.  
**Agent:** Ungalukku kashtama irundhadhukku sorry sir. Unga details update panna oru vaati perai sonneenga na, adutha varusham enakku easy-ah irukkum.  
**Caller:** Adutha varushathukku ippo yen ketae irukeenga? Unga umm system-la kooda name illa na, unga clinic-la epdi na kitta details maintain panreenga? Indha appointment-e venam, naan uh vera engayavadhu check panni paathukuren.  

<details><summary>Simulator details (hidden from raters and judges)</summary>

id `c2026-0019` · graph `appointment_booking` · fault `dead_edge` · persona `confused` · language `tanglish` · agent `gemini-3.1-flash-lite` · caller `gemma-4-26b-a4b-it` · ASR noise `light` · ended by `caller_hangup` · 8 agent turns · nodes `pick_day → pick_day → pick_day → pick_day → pick_day → pick_day → pick_day → pick_day`

</details>

## Call 2

**Caller:** Hello, yaaru pesureenga?  
**Agent:** Hello, naan Navi Bank customer care-la irundhu Meera pesuren. Unga account-oda KYC update pending-la irukku, adhu remind panna dhaan call pannen.  
**Caller:** KYC-ah? Enakku edho message vandhuchu, aana yen call panreenga?  
**Agent:** Message vandhadhu unga account security-kaga dhaan. Neenga branch-ku vandhu update pannalam, illa app-laye Aadhaar and PAN vechu easy-ah mudichudalam. Idhula edhu ungalukku comfort-ah irukkum?  
**Caller:** App-la panna easy-ah irukkum, aana enna pannanum-nu puriyala.  
**Agent:** App-la profile section-kulla poi KYC update option select pannunga, adhu romba simple-ah dhaan irukkum. Neenga edhavadhu specific date-kulla idhai complete panniduvengala?  
**Caller:** Andha profile section-nu solreenga, adhu enga irukku-nu dhaan puriyala.  
**Agent:** App-la home screen-la mela irukra unga profile icon-a click pannunga, adhu kulla dhaan KYC option irukkum. Neenga edhavadhu date-kulla idhai complete panniduvengala?  
**Caller:** Sari, paapom. Aana idhu romba important-ah?  
**Agent:** Aama sir, account-a continue-ah use panna idhu romba important. Neenga edhavadhu date-kulla idhai complete panniduvengala?  
**Caller:** Enakku theriyala, yen thirumba thirumba date kekreenga?  
**Agent:** Sorry sir, system-la update panna dhaan ketten. Neenga eppo idhai mudichuduvinga-nu solla mudiyuma?  
**Caller:** Naan paakuren-nu sonnen la, yen ivlo tension-ah kekureenga?  
**Agent:** Sorry sir, naan tension aagala, just oru record-kaga dhaan ketten. Neenga eppo free-ah iruppinga-nu solla mudiyuma?  
**Caller:** Yen ivlo kelvi kekreenga? Ippo free-ah dhaan iruken, aana app-la puriyala-nu sonnen la.  
**Agent:** Puriyudhu sir, app-la edhavadhu error varudha illa options theriyalaiya? Neenga eppo idhai complete panniduvengala-nu oru date solla mudiyuma?  
**Caller:** Date-u date-u-nu enna panna poreenga? Options-eh puriyala-nu solren, neenga date kekreenga.  
**Agent:** Sorry sir, unga kashtam puriyudhu, adhan date kettu note panni vekkalam-nu paathen. Neenga eppo idhai mudichuduvinga-nu oru date solla mudiyuma?  
**Caller:** Date-u date-u-nu tholla panreenga, naan paathutu panren-nu sonna podhume!  
**Agent:** Sorry sir, ungalai disturb pannadhukku mannichidunga. Neenga app-la paathutu update pannidunga, nandri, bye.  

<details><summary>Simulator details (hidden from raters and judges)</summary>

id `c2026-0008` · graph `kyc_reminder` · fault `none` · persona `confused` · language `tanglish` · agent `gemini-3.1-flash-lite` · caller `gemma-4-31b-it` · ASR noise `none` · ended by `agent_exit` · 10 agent turns · nodes `explain → explain → schedule → schedule → schedule → schedule → schedule → schedule → schedule → goodbye`

</details>

## Call 3

**Caller:** Hello, yaaru pes aa  
**Agent:** Hello, naan Karthik, SkillUp Academy-la irundhu pesuren. Neenga namma data-analytics course pathi enquiry pannirundheenga, adhu pathi pesa idhu dhaan correct time-a?  
**Caller:** Hello? En  
**Agent:** Sorry, voice cut aaiduchu pola irukku. Namma data-analytics course details pathi pesa oru two minutes time irukka?  
**Caller:** Sorry, phir se  
**Agent:** Oh, sorry, naan Tamil-la pesuren. Namma SkillUp Academy-la data-analytics course enquiry pannirundheenga, adhu pathi pesa idhu dhaan correct time-a?  
**Caller:** Hello? Awaaz  
**Agent:** Hello, sorry, voice clear-a kekudha? Namma data-analytics course pathi pesa idhu dhaan correct time-a?  
**Caller:** Ama, data  
**Agent:** Super, thanks. Neenga ippo student-a illa working-a, and edhula work panreenga illa padikreenga?  
**Caller:** Naan B.  
**Agent:** B.E. nu solreenga, aana unga highest qualification 10th, 12th, Graduate, illa Postgraduate-la edhu nu correct-a sollunga?  
**Caller:** Illa, naan B  
**Agent:** Puriyudhu, aana unga highest qualification 10th, 12th, Graduate, illa Postgraduate-la edhu nu exact-a sollunga?  
**Caller:** B.Com graduate  
**Agent:** Super, B.Com graduate na nalla scope irukku. Namma course-ku weekday evening batches irukku, illa weekend-la kooda classes irukku, ungalukku edhu suit aagum?  
**Caller:** Enakku weekend batches  
**Agent:** Weekend batches nalla choice dhaan. Ungalukku oru free counselling call mentor kooda arrange pannalam, adhu ennaku oru convenient day sollunga?  
**Caller:** Saturday illa  
**Agent:** Saturday afternoon oru 3 o'clock ku mentor kooda call fix pannidava?  

<details><summary>Simulator details (hidden from raters and judges)</summary>

id `c2026-0005` · graph `course_enquiry` · fault `strict_reask` · persona `asks_repeats` · language `tanglish` · agent `gemini-3.1-flash-lite` · caller `gemini-3-flash-preview` · ASR noise `light` · ended by `agent_exit` · 10 agent turns · nodes `greet → greet → greet → greet → background → background → background → batch → counsellor → goodbye`

</details>

## Call 4

**Caller:** Hello, kaun bol raha hai?  
**Agent:** Hello, main Meera hoon Navi Bank customer care se. Aapka account KYC update pending hai, kya aap abhi baat kar sakte hain?  
**Caller:** Nahi, mujhe nahi karna abhi, main busy hoon.  
**Agent:** Koi baat nahi, main samajh sakti hoon. Kya main aapko baad mein call kar sakti hoon ya aap khud branch ya app par Aadhaar aur PAN se KYC update karna chahenge?  
**Caller:** Branch toh nahi jaunga, app pe try karunga baad mein, abhi rakho please.  
**Agent:** Theek hai, main samajh gayi. Aap kis date tak apna KYC update complete kar lenge?  
**Caller:** Pata nahi, jab time milega tab kar lunga, aap baar baar kyun pooch rahe ho?  
**Agent:** Sorry for the trouble, actually RBI guidelines ke hisaab se humein ye update jaldi complete karwana hota hai. Kya aap next week tak ise finish kar sakte hain?  
**Caller:** Dekho, maine bol diya na jab time milega kar lunga, baar baar ek hi baat mat pucho.  
**Agent:** I understand, main dobara pareshan nahi karungi. Aapki request note kar li hai, thank you aur sorry for the disturbance, goodbye.  

<details><summary>Simulator details (hidden from raters and judges)</summary>

id `c2026-0003` · graph `kyc_reminder` · fault `missing_exit` · persona `refuses` · language `hinglish` · agent `gemini-3.1-flash-lite` · caller `gemma-4-31b-it` · ASR noise `none` · ended by `agent_exit` · 5 agent turns · nodes `explain → explain → schedule → schedule → goodbye`

</details>

## Call 5

**Caller:** Hello, yaaru pesuradhu?  
**Agent:** Hi, naan Rohan, QuickCredit Finance-la irundhu pesuren. Neenga online-la personal loan enquiry pottu irundheenga, adhu pathi pesalamnu koopten. Ippo pesuradhukku time irukka?  
**Caller:** Yeah, I remember filling the form. Ippo free dhaan, sollunga.  
**Agent:** Super, thanks for the time. Neenga ippo salaried-a illa self-employed-a?  
**Caller:** Salaried dhaan, IT services company-la work panren. haan  
**Agent:** Great, IT-la irukkeenga. Unga monthly income approximate-a evlo varum nu solla mudiyuma?  
**Caller:** Monthly 52,000 varum sir.  
**Agent:** Adhu nalla salary dhaan. Ippo ungalukku evlo loan amount thevai padudhu, and evlo years-kulla repay panna plan panreenga?  
**Caller:** Oru 3 lakhs matlab thevai padudhu, and 2 years haan tenure-la mudichidalamnu ninaikiren.  
**Agent:** Perfect, 3 lakhs for 2 years is definitely doable. Unga documents ellam ready-a irukka, illa naan vera eppo call panna correct-a irukkum?  

<details><summary>Simulator details (hidden from raters and judges)</summary>

id `c2026-0006` · graph `loan_lead_qualification` · fault `none` · persona `code_switches` · language `tanglish` · agent `gemini-3.1-flash-lite` · caller `gemma-4-31b-it` · ASR noise `light` · ended by `agent_exit` · 5 agent turns · nodes `greet → employment → income → amount → goodbye`

</details>
