/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 21:30:18 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n326, n327, n328, n329, n330, n331, n332, n333, n334, n335, n336,
         n337, n338, n339, n340, n341, n342, n343, n344, n345, n346, n347,
         n348, n349, n350, n351, n352, n353, n354, n355, n356, n357, n358,
         n359, n360, n361, n362, n363, n364, n365, n366, n367, n368, n369,
         n370, n371, n372, n373, n374, n375, n376, n377, n378, n379, n380,
         n381, n382, n383, n384, n385, n386, n387, n388, n389, n390, n391,
         n392, n393, n394, n395, n396, n397, n398, n399, n400, n401, n402,
         n403, n404, n405, n406, n407, n408, n409, n410, n411, n412, n413,
         n414, n415, n416, n417, n418, n419, n420, n421, n422, n423, n424,
         n425, n426, n427, n428, n429, n430, n431, n432, n433, n434, n435,
         n436, n437, n438, n439, n440, n441, n442, n443, n444, n445, n446,
         n447, n448, n449, n450, n451, n452, n453, n454, n455, n456, n457,
         n458, n459, n460, n461, n462, n463, n464, n465, n466, n467, n468,
         n469, n470, n471, n472, n473, n474, n475, n476, n477, n478, n479,
         n480, n481, n482, n483, n484, n485, n486, n487, n488, n489, n490,
         n491, n492, n493, n494, n495, n496, n497, n498, n499, n500, n501,
         n502, n503, n504, n505, n506, n507, n508, n509, n510, n511, n512,
         n513, n514, n515, n516, n517, n518, n519, n520, n521, n522, n523,
         n524, n525, n526, n527, n528, n529, n530, n531, n532, n533, n534,
         n535, n536, n537, n538, n539, n540, n541, n542, n543, n544, n545,
         n546, n547, n548, n549, n550, n551, n552, n553, n554, n555, n556,
         n557, n558, n559, n560, n561, n562, n563, n564, n565, n566, n567,
         n568, n569, n570, n571, n572, n573, n574, n575, n576, n577, n578,
         n579, n580, n581, n582, n583, n584, n585, n586, n587, n588, n589,
         n590, n591, n592, n593, n594, n595, n596, n597, n598, n599, n600,
         n601, n602, n603, n604, n605, n606, n607, n608, n609, n610, n611,
         n612, n613, n614, n615, n616, n617, n618, n619, n620, n621, n622,
         n623, n624, n625, n626, n627, n628, n629, n630, n631, n632, n633,
         n634, n635, n636, n637, n638, n639, n640, n641, n642, n643, n644,
         n645, n646, n647, n648, n649;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n344), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n343), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n342), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n341), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n339), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n338), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n337), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n336), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n335), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n333), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n332), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n331), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n330), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n347), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n353), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n352), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n348), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n356), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n354), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n329), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n349), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n351), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n355), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n328), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n350), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n327), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n326), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n357), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n346), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n345), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n340), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n334), .CLK(clk), .QN(w_reg[3]) );
  XOR2xp5_ASAP7_75t_R U360 ( .A(n637), .B(n636), .Y(n626) );
  AOI22xp33_ASAP7_75t_R U361 ( .A1(w_reg[4]), .A2(in_reg[3]), .B1(w_reg[3]), 
        .B2(in_reg[4]), .Y(n419) );
  AOI22xp33_ASAP7_75t_R U362 ( .A1(w_reg[2]), .A2(in_reg[0]), .B1(w_reg[1]), 
        .B2(in_reg[1]), .Y(n362) );
  OAI21xp33_ASAP7_75t_R U363 ( .A1(n397), .A2(n389), .B(n390), .Y(n388) );
  AOI22xp33_ASAP7_75t_R U364 ( .A1(w_reg[4]), .A2(in_reg[1]), .B1(w_reg[5]), 
        .B2(in_reg[0]), .Y(n400) );
  OAI22xp33_ASAP7_75t_R U365 ( .A1(n537), .A2(n646), .B1(n538), .B2(n441), .Y(
        n380) );
  OAI21xp33_ASAP7_75t_R U366 ( .A1(n413), .A2(n419), .B(n412), .Y(n411) );
  OAI21xp33_ASAP7_75t_R U367 ( .A1(n560), .A2(n558), .B(n559), .Y(n557) );
  OAI22xp33_ASAP7_75t_R U368 ( .A1(n522), .A2(n647), .B1(n430), .B2(n518), .Y(
        n398) );
  OAI21xp33_ASAP7_75t_R U369 ( .A1(n549), .A2(n550), .B(n553), .Y(n598) );
  AOI22xp33_ASAP7_75t_R U370 ( .A1(in_reg[7]), .A2(w_reg[6]), .B1(in_reg[6]), 
        .B2(w_reg[7]), .Y(n625) );
  OAI21xp33_ASAP7_75t_R U371 ( .A1(n360), .A2(n362), .B(n359), .Y(n358) );
  OAI21xp33_ASAP7_75t_R U372 ( .A1(n618), .A2(n617), .B(n602), .Y(n603) );
  OAI21xp33_ASAP7_75t_R U373 ( .A1(n488), .A2(n641), .B(n491), .Y(n393) );
  AOI21xp33_ASAP7_75t_R U374 ( .A1(n633), .A2(n632), .B(n631), .Y(n635) );
  OAI22xp33_ASAP7_75t_R U375 ( .A1(n630), .A2(n629), .B1(n628), .B2(n627), .Y(
        n631) );
  INVxp33_ASAP7_75t_R U376 ( .A(w[3]), .Y(n334) );
  INVxp33_ASAP7_75t_R U377 ( .A(in[1]), .Y(n340) );
  INVxp33_ASAP7_75t_R U378 ( .A(in[6]), .Y(n345) );
  INVxp33_ASAP7_75t_R U379 ( .A(in[7]), .Y(n346) );
  INVxp33_ASAP7_75t_R U380 ( .A(in[5]), .Y(n344) );
  INVxp33_ASAP7_75t_R U381 ( .A(in[4]), .Y(n343) );
  INVxp33_ASAP7_75t_R U382 ( .A(in[3]), .Y(n342) );
  INVxp33_ASAP7_75t_R U383 ( .A(in[2]), .Y(n341) );
  INVxp33_ASAP7_75t_R U384 ( .A(in[0]), .Y(n339) );
  INVxp33_ASAP7_75t_R U385 ( .A(w[7]), .Y(n338) );
  INVxp33_ASAP7_75t_R U386 ( .A(w[6]), .Y(n337) );
  INVxp33_ASAP7_75t_R U387 ( .A(w[5]), .Y(n336) );
  INVxp33_ASAP7_75t_R U388 ( .A(w[4]), .Y(n335) );
  INVxp33_ASAP7_75t_R U389 ( .A(w[2]), .Y(n333) );
  INVxp33_ASAP7_75t_R U390 ( .A(w[1]), .Y(n332) );
  INVxp33_ASAP7_75t_R U391 ( .A(w[0]), .Y(n331) );
  NAND2xp33_ASAP7_75t_R U392 ( .A(w_reg[0]), .B(in_reg[0]), .Y(n357) );
  NAND4xp25_ASAP7_75t_R U393 ( .A(w_reg[1]), .B(in_reg[1]), .C(w_reg[0]), .D(
        in_reg[0]), .Y(n648) );
  NAND4xp25_ASAP7_75t_R U394 ( .A(w_reg[2]), .B(w_reg[1]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n361) );
  INVxp33_ASAP7_75t_R U395 ( .A(n361), .Y(n360) );
  NAND2xp33_ASAP7_75t_R U396 ( .A(in_reg[2]), .B(w_reg[0]), .Y(n359) );
  OAI31xp33_ASAP7_75t_R U397 ( .A1(n360), .A2(n359), .A3(n362), .B(n358), .Y(
        n645) );
  NOR2xp33_ASAP7_75t_R U398 ( .A(n648), .B(n645), .Y(n644) );
  NAND2xp33_ASAP7_75t_R U399 ( .A(w_reg[3]), .B(in_reg[0]), .Y(n371) );
  NAND2xp33_ASAP7_75t_R U400 ( .A(w_reg[2]), .B(in_reg[1]), .Y(n370) );
  NAND2xp33_ASAP7_75t_R U401 ( .A(in_reg[2]), .B(w_reg[1]), .Y(n369) );
  FAx1_ASAP7_75t_R U402 ( .A(n371), .B(n370), .CI(n369), .SN(n375) );
  INVxp33_ASAP7_75t_R U403 ( .A(in_reg[3]), .Y(n430) );
  INVxp33_ASAP7_75t_R U404 ( .A(w_reg[0]), .Y(n366) );
  NOR2xp33_ASAP7_75t_R U405 ( .A(n430), .B(n366), .Y(n376) );
  INVxp33_ASAP7_75t_R U406 ( .A(n376), .Y(n363) );
  INVxp33_ASAP7_75t_R U407 ( .A(in_reg[2]), .Y(n514) );
  OAI31xp33_ASAP7_75t_R U408 ( .A1(n362), .A2(n366), .A3(n514), .B(n361), .Y(
        n374) );
  FAx1_ASAP7_75t_R U409 ( .A(n375), .B(n363), .CI(n374), .SN(n364) );
  NAND2xp33_ASAP7_75t_R U410 ( .A(n644), .B(n364), .Y(n643) );
  OAI21xp33_ASAP7_75t_R U411 ( .A1(n644), .A2(n364), .B(n643), .Y(n350) );
  INVxp33_ASAP7_75t_R U412 ( .A(in_reg[4]), .Y(n522) );
  NAND2xp33_ASAP7_75t_R U413 ( .A(in_reg[3]), .B(w_reg[1]), .Y(n365) );
  NAND4xp25_ASAP7_75t_R U414 ( .A(in_reg[4]), .B(in_reg[3]), .C(w_reg[1]), .D(
        w_reg[0]), .Y(n387) );
  INVxp33_ASAP7_75t_R U415 ( .A(n387), .Y(n458) );
  O2A1O1Ixp33_ASAP7_75t_R U416 ( .A1(n366), .A2(n522), .B(n365), .C(n458), .Y(
        n379) );
  INVxp33_ASAP7_75t_R U417 ( .A(n379), .Y(n373) );
  NAND4xp25_ASAP7_75t_R U418 ( .A(w_reg[4]), .B(w_reg[3]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n381) );
  INVxp33_ASAP7_75t_R U419 ( .A(w_reg[4]), .Y(n537) );
  INVxp33_ASAP7_75t_R U420 ( .A(in_reg[0]), .Y(n646) );
  INVxp33_ASAP7_75t_R U421 ( .A(w_reg[3]), .Y(n538) );
  INVxp33_ASAP7_75t_R U422 ( .A(in_reg[1]), .Y(n441) );
  NAND2xp33_ASAP7_75t_R U423 ( .A(in_reg[2]), .B(w_reg[2]), .Y(n368) );
  NAND3xp33_ASAP7_75t_R U424 ( .A(n368), .B(n381), .C(n380), .Y(n367) );
  A2O1A1Ixp33_ASAP7_75t_R U425 ( .A1(n381), .A2(n380), .B(n368), .C(n367), .Y(
        n378) );
  INVxp33_ASAP7_75t_R U426 ( .A(n378), .Y(n372) );
  MAJIxp5_ASAP7_75t_R U427 ( .A(n371), .B(n370), .C(n369), .Y(n377) );
  FAx1_ASAP7_75t_R U428 ( .A(n373), .B(n372), .CI(n377), .SN(n392) );
  MAJIxp5_ASAP7_75t_R U429 ( .A(n376), .B(n375), .C(n374), .Y(n391) );
  NOR2xp33_ASAP7_75t_R U430 ( .A(n392), .B(n391), .Y(n488) );
  MAJIxp5_ASAP7_75t_R U431 ( .A(n379), .B(n378), .C(n377), .Y(n485) );
  INVxp33_ASAP7_75t_R U432 ( .A(n380), .Y(n382) );
  INVxp33_ASAP7_75t_R U433 ( .A(w_reg[2]), .Y(n518) );
  OAI31xp33_ASAP7_75t_R U434 ( .A1(n382), .A2(n518), .A3(n514), .B(n381), .Y(
        n456) );
  NAND4xp25_ASAP7_75t_R U435 ( .A(w_reg[4]), .B(w_reg[5]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n399) );
  INVxp33_ASAP7_75t_R U436 ( .A(n400), .Y(n385) );
  NAND2xp33_ASAP7_75t_R U437 ( .A(w_reg[3]), .B(in_reg[2]), .Y(n384) );
  NAND3xp33_ASAP7_75t_R U438 ( .A(n384), .B(n399), .C(n385), .Y(n383) );
  A2O1A1Ixp33_ASAP7_75t_R U439 ( .A1(n399), .A2(n385), .B(n384), .C(n383), .Y(
        n457) );
  INVxp33_ASAP7_75t_R U440 ( .A(n457), .Y(n386) );
  FAx1_ASAP7_75t_R U441 ( .A(n456), .B(n387), .CI(n386), .SN(n484) );
  INVxp33_ASAP7_75t_R U442 ( .A(w_reg[1]), .Y(n647) );
  NOR4xp25_ASAP7_75t_R U443 ( .A(n522), .B(n430), .C(n518), .D(n647), .Y(n397)
         );
  NAND2xp33_ASAP7_75t_R U444 ( .A(in_reg[5]), .B(w_reg[0]), .Y(n390) );
  INVxp33_ASAP7_75t_R U445 ( .A(n398), .Y(n389) );
  OAI31xp33_ASAP7_75t_R U446 ( .A1(n397), .A2(n390), .A3(n389), .B(n388), .Y(
        n483) );
  FAx1_ASAP7_75t_R U447 ( .A(n485), .B(n484), .CI(n483), .SN(n491) );
  HAxp5_ASAP7_75t_R U448 ( .A(n392), .B(n391), .SN(n642) );
  NOR2xp33_ASAP7_75t_R U449 ( .A(n643), .B(n642), .Y(n641) );
  OAI31xp33_ASAP7_75t_R U450 ( .A1(n488), .A2(n491), .A3(n641), .B(n393), .Y(
        n355) );
  NAND2xp33_ASAP7_75t_R U451 ( .A(w_reg[4]), .B(in_reg[4]), .Y(n447) );
  NAND2xp33_ASAP7_75t_R U452 ( .A(w_reg[3]), .B(in_reg[5]), .Y(n446) );
  NAND2xp33_ASAP7_75t_R U453 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n445) );
  FAx1_ASAP7_75t_R U454 ( .A(n447), .B(n446), .CI(n445), .SN(n450) );
  INVxp33_ASAP7_75t_R U455 ( .A(w_reg[7]), .Y(n589) );
  OAI211xp5_ASAP7_75t_R U456 ( .A1(n589), .A2(n441), .B(w_reg[6]), .C(
        in_reg[2]), .Y(n396) );
  INVxp33_ASAP7_75t_R U457 ( .A(w_reg[6]), .Y(n624) );
  OAI211xp5_ASAP7_75t_R U458 ( .A1(n624), .A2(n514), .B(w_reg[7]), .C(
        in_reg[1]), .Y(n395) );
  NAND2xp33_ASAP7_75t_R U459 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n442) );
  NAND3xp33_ASAP7_75t_R U460 ( .A(n442), .B(n396), .C(n395), .Y(n394) );
  A2O1A1Ixp33_ASAP7_75t_R U461 ( .A1(n396), .A2(n395), .B(n442), .C(n394), .Y(
        n449) );
  NAND2xp33_ASAP7_75t_R U462 ( .A(in_reg[7]), .B(w_reg[1]), .Y(n511) );
  FAx1_ASAP7_75t_R U463 ( .A(n450), .B(n449), .CI(n511), .SN(n472) );
  NAND2xp33_ASAP7_75t_R U464 ( .A(in_reg[6]), .B(w_reg[0]), .Y(n460) );
  AOI31xp33_ASAP7_75t_R U465 ( .A1(n398), .A2(w_reg[0]), .A3(in_reg[5]), .B(
        n397), .Y(n461) );
  OAI31xp33_ASAP7_75t_R U466 ( .A1(n400), .A2(n514), .A3(n538), .B(n399), .Y(
        n459) );
  INVxp33_ASAP7_75t_R U467 ( .A(n459), .Y(n401) );
  MAJx2_ASAP7_75t_R U468 ( .A(n460), .B(n461), .C(n401), .Y(n469) );
  OAI211xp5_ASAP7_75t_R U469 ( .A1(n589), .A2(n646), .B(w_reg[6]), .C(
        in_reg[1]), .Y(n404) );
  OAI211xp5_ASAP7_75t_R U470 ( .A1(n624), .A2(n441), .B(w_reg[7]), .C(
        in_reg[0]), .Y(n403) );
  NAND2xp33_ASAP7_75t_R U471 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n415) );
  NAND3xp33_ASAP7_75t_R U472 ( .A(n415), .B(n404), .C(n403), .Y(n402) );
  A2O1A1Ixp33_ASAP7_75t_R U473 ( .A1(n404), .A2(n403), .B(n415), .C(n402), .Y(
        n424) );
  NAND2xp33_ASAP7_75t_R U474 ( .A(w_reg[5]), .B(in_reg[1]), .Y(n410) );
  NAND2xp33_ASAP7_75t_R U475 ( .A(w_reg[6]), .B(in_reg[0]), .Y(n409) );
  NAND2xp33_ASAP7_75t_R U476 ( .A(w_reg[4]), .B(in_reg[2]), .Y(n408) );
  MAJIxp5_ASAP7_75t_R U477 ( .A(n410), .B(n409), .C(n408), .Y(n423) );
  NAND2xp33_ASAP7_75t_R U478 ( .A(w_reg[3]), .B(in_reg[3]), .Y(n407) );
  NAND2xp33_ASAP7_75t_R U479 ( .A(in_reg[4]), .B(w_reg[2]), .Y(n406) );
  NAND2xp33_ASAP7_75t_R U480 ( .A(in_reg[5]), .B(w_reg[1]), .Y(n405) );
  MAJIxp5_ASAP7_75t_R U481 ( .A(n407), .B(n406), .C(n405), .Y(n422) );
  FAx1_ASAP7_75t_R U482 ( .A(n424), .B(n423), .CI(n422), .SN(n468) );
  FAx1_ASAP7_75t_R U483 ( .A(n407), .B(n406), .CI(n405), .SN(n463) );
  FAx1_ASAP7_75t_R U484 ( .A(n410), .B(n409), .CI(n408), .SN(n462) );
  NAND2xp33_ASAP7_75t_R U485 ( .A(n463), .B(n462), .Y(n467) );
  MAJIxp5_ASAP7_75t_R U486 ( .A(n469), .B(n468), .C(n467), .Y(n471) );
  NAND4xp25_ASAP7_75t_R U487 ( .A(w_reg[4]), .B(w_reg[3]), .C(in_reg[4]), .D(
        in_reg[3]), .Y(n418) );
  INVxp33_ASAP7_75t_R U488 ( .A(n418), .Y(n413) );
  INVxp33_ASAP7_75t_R U489 ( .A(in_reg[5]), .Y(n542) );
  NOR2xp33_ASAP7_75t_R U490 ( .A(n542), .B(n518), .Y(n412) );
  OAI31xp33_ASAP7_75t_R U491 ( .A1(n413), .A2(n412), .A3(n419), .B(n411), .Y(
        n464) );
  NAND2xp33_ASAP7_75t_R U492 ( .A(in_reg[6]), .B(w_reg[1]), .Y(n414) );
  INVxp33_ASAP7_75t_R U493 ( .A(in_reg[6]), .Y(n623) );
  AOI211xp5_ASAP7_75t_R U494 ( .A1(in_reg[7]), .A2(w_reg[0]), .B(n623), .C(
        n647), .Y(n440) );
  AOI31xp33_ASAP7_75t_R U495 ( .A1(in_reg[7]), .A2(w_reg[0]), .A3(n414), .B(
        n440), .Y(n466) );
  NAND2xp33_ASAP7_75t_R U496 ( .A(n464), .B(n466), .Y(n427) );
  INVxp33_ASAP7_75t_R U497 ( .A(n427), .Y(n426) );
  NOR2xp33_ASAP7_75t_R U498 ( .A(n589), .B(n646), .Y(n417) );
  NAND2xp33_ASAP7_75t_R U499 ( .A(w_reg[6]), .B(in_reg[1]), .Y(n416) );
  MAJIxp5_ASAP7_75t_R U500 ( .A(n417), .B(n416), .C(n415), .Y(n439) );
  INVxp33_ASAP7_75t_R U501 ( .A(n439), .Y(n421) );
  INVxp33_ASAP7_75t_R U502 ( .A(n440), .Y(n420) );
  OAI31xp33_ASAP7_75t_R U503 ( .A1(n419), .A2(n518), .A3(n542), .B(n418), .Y(
        n438) );
  FAx1_ASAP7_75t_R U504 ( .A(n421), .B(n420), .CI(n438), .SN(n429) );
  INVxp33_ASAP7_75t_R U505 ( .A(n429), .Y(n425) );
  MAJIxp5_ASAP7_75t_R U506 ( .A(n424), .B(n423), .C(n422), .Y(n428) );
  FAx1_ASAP7_75t_R U507 ( .A(n426), .B(n425), .CI(n428), .SN(n470) );
  MAJIxp5_ASAP7_75t_R U508 ( .A(n472), .B(n471), .C(n470), .Y(n502) );
  MAJIxp5_ASAP7_75t_R U509 ( .A(n429), .B(n428), .C(n427), .Y(n504) );
  OAI211xp5_ASAP7_75t_R U510 ( .A1(n624), .A2(n430), .B(w_reg[7]), .C(
        in_reg[2]), .Y(n433) );
  OAI211xp5_ASAP7_75t_R U511 ( .A1(n589), .A2(n514), .B(in_reg[3]), .C(
        w_reg[6]), .Y(n432) );
  NAND2xp33_ASAP7_75t_R U512 ( .A(in_reg[4]), .B(w_reg[5]), .Y(n515) );
  NAND3xp33_ASAP7_75t_R U513 ( .A(n515), .B(n433), .C(n432), .Y(n431) );
  A2O1A1Ixp33_ASAP7_75t_R U514 ( .A1(n433), .A2(n432), .B(n515), .C(n431), .Y(
        n513) );
  OAI211xp5_ASAP7_75t_R U515 ( .A1(n623), .A2(n538), .B(in_reg[7]), .C(
        w_reg[2]), .Y(n436) );
  INVxp33_ASAP7_75t_R U516 ( .A(in_reg[7]), .Y(n541) );
  OAI211xp5_ASAP7_75t_R U517 ( .A1(n541), .A2(n518), .B(w_reg[3]), .C(
        in_reg[6]), .Y(n435) );
  NAND2xp33_ASAP7_75t_R U518 ( .A(w_reg[4]), .B(in_reg[5]), .Y(n519) );
  NAND3xp33_ASAP7_75t_R U519 ( .A(n519), .B(n436), .C(n435), .Y(n434) );
  A2O1A1Ixp33_ASAP7_75t_R U520 ( .A1(n436), .A2(n435), .B(n519), .C(n434), .Y(
        n512) );
  INVxp33_ASAP7_75t_R U521 ( .A(n512), .Y(n437) );
  HAxp5_ASAP7_75t_R U522 ( .A(n513), .B(n437), .SN(n506) );
  INVxp33_ASAP7_75t_R U523 ( .A(n506), .Y(n455) );
  MAJIxp5_ASAP7_75t_R U524 ( .A(n440), .B(n439), .C(n438), .Y(n527) );
  INVxp33_ASAP7_75t_R U525 ( .A(n527), .Y(n453) );
  INVxp33_ASAP7_75t_R U526 ( .A(n511), .Y(n451) );
  NOR2xp33_ASAP7_75t_R U527 ( .A(n589), .B(n441), .Y(n444) );
  NAND2xp33_ASAP7_75t_R U528 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n443) );
  MAJIxp5_ASAP7_75t_R U529 ( .A(n444), .B(n443), .C(n442), .Y(n509) );
  INVxp33_ASAP7_75t_R U530 ( .A(n509), .Y(n448) );
  MAJIxp5_ASAP7_75t_R U531 ( .A(n447), .B(n446), .C(n445), .Y(n510) );
  FAx1_ASAP7_75t_R U532 ( .A(n451), .B(n448), .CI(n510), .SN(n529) );
  INVxp33_ASAP7_75t_R U533 ( .A(n529), .Y(n452) );
  MAJIxp5_ASAP7_75t_R U534 ( .A(n451), .B(n450), .C(n449), .Y(n528) );
  FAx1_ASAP7_75t_R U535 ( .A(n453), .B(n452), .CI(n528), .SN(n505) );
  INVxp33_ASAP7_75t_R U536 ( .A(n505), .Y(n454) );
  FAx1_ASAP7_75t_R U537 ( .A(n504), .B(n455), .CI(n454), .SN(n501) );
  NOR2xp33_ASAP7_75t_R U538 ( .A(n502), .B(n501), .Y(n503) );
  MAJIxp5_ASAP7_75t_R U539 ( .A(n458), .B(n457), .C(n456), .Y(n478) );
  FAx1_ASAP7_75t_R U540 ( .A(n461), .B(n460), .CI(n459), .SN(n479) );
  HAxp5_ASAP7_75t_R U541 ( .A(n463), .B(n462), .SN(n480) );
  MAJIxp5_ASAP7_75t_R U542 ( .A(n478), .B(n479), .C(n480), .Y(n474) );
  INVxp33_ASAP7_75t_R U543 ( .A(n464), .Y(n465) );
  HAxp5_ASAP7_75t_R U544 ( .A(n466), .B(n465), .SN(n476) );
  FAx1_ASAP7_75t_R U545 ( .A(n469), .B(n468), .CI(n467), .SN(n473) );
  MAJIxp5_ASAP7_75t_R U546 ( .A(n474), .B(n476), .C(n473), .Y(n497) );
  FAx1_ASAP7_75t_R U547 ( .A(n472), .B(n471), .CI(n470), .SN(n496) );
  NOR2xp33_ASAP7_75t_R U548 ( .A(n497), .B(n496), .Y(n500) );
  INVxp33_ASAP7_75t_R U549 ( .A(n473), .Y(n477) );
  INVxp33_ASAP7_75t_R U550 ( .A(n474), .Y(n475) );
  FAx1_ASAP7_75t_R U551 ( .A(n477), .B(n476), .CI(n475), .SN(n494) );
  INVxp33_ASAP7_75t_R U552 ( .A(n478), .Y(n482) );
  INVxp33_ASAP7_75t_R U553 ( .A(n479), .Y(n481) );
  FAx1_ASAP7_75t_R U554 ( .A(n482), .B(n481), .CI(n480), .SN(n487) );
  MAJIxp5_ASAP7_75t_R U555 ( .A(n485), .B(n484), .C(n483), .Y(n486) );
  NAND2xp33_ASAP7_75t_R U556 ( .A(n487), .B(n486), .Y(n493) );
  NOR2xp33_ASAP7_75t_R U557 ( .A(n494), .B(n493), .Y(n495) );
  HAxp5_ASAP7_75t_R U558 ( .A(n487), .B(n486), .SN(n490) );
  NAND2xp33_ASAP7_75t_R U559 ( .A(n488), .B(n491), .Y(n489) );
  NOR2xp33_ASAP7_75t_R U560 ( .A(n490), .B(n489), .Y(n492) );
  HAxp5_ASAP7_75t_R U561 ( .A(n490), .B(n489), .SN(n610) );
  NAND2xp33_ASAP7_75t_R U562 ( .A(n491), .B(n641), .Y(n609) );
  NOR2xp33_ASAP7_75t_R U563 ( .A(n610), .B(n609), .Y(n608) );
  NOR2xp33_ASAP7_75t_R U564 ( .A(n492), .B(n608), .Y(n613) );
  HAxp5_ASAP7_75t_R U565 ( .A(n494), .B(n493), .SN(n612) );
  NOR2xp33_ASAP7_75t_R U566 ( .A(n613), .B(n612), .Y(n611) );
  NOR2xp33_ASAP7_75t_R U567 ( .A(n495), .B(n611), .Y(n640) );
  INVxp33_ASAP7_75t_R U568 ( .A(n496), .Y(n499) );
  INVxp33_ASAP7_75t_R U569 ( .A(n497), .Y(n498) );
  HAxp5_ASAP7_75t_R U570 ( .A(n499), .B(n498), .SN(n639) );
  NOR2xp33_ASAP7_75t_R U571 ( .A(n640), .B(n639), .Y(n638) );
  NOR2xp33_ASAP7_75t_R U572 ( .A(n500), .B(n638), .Y(n536) );
  HAxp5_ASAP7_75t_R U573 ( .A(n502), .B(n501), .SN(n535) );
  NOR2xp33_ASAP7_75t_R U574 ( .A(n536), .B(n535), .Y(n534) );
  NOR2xp33_ASAP7_75t_R U575 ( .A(n503), .B(n534), .Y(n533) );
  MAJIxp5_ASAP7_75t_R U576 ( .A(n506), .B(n505), .C(n504), .Y(n574) );
  NAND2xp33_ASAP7_75t_R U577 ( .A(w_reg[4]), .B(in_reg[6]), .Y(n508) );
  NAND3xp33_ASAP7_75t_R U578 ( .A(n508), .B(in_reg[7]), .C(w_reg[3]), .Y(n507)
         );
  A2O1A1Ixp33_ASAP7_75t_R U579 ( .A1(w_reg[3]), .A2(in_reg[7]), .B(n508), .C(
        n507), .Y(n567) );
  MAJIxp5_ASAP7_75t_R U580 ( .A(n511), .B(n510), .C(n509), .Y(n566) );
  NAND2xp33_ASAP7_75t_R U581 ( .A(n513), .B(n512), .Y(n565) );
  FAx1_ASAP7_75t_R U582 ( .A(n567), .B(n566), .CI(n565), .SN(n570) );
  NOR2xp33_ASAP7_75t_R U583 ( .A(n589), .B(n514), .Y(n517) );
  NAND2xp33_ASAP7_75t_R U584 ( .A(w_reg[6]), .B(in_reg[3]), .Y(n516) );
  MAJx2_ASAP7_75t_R U585 ( .A(n517), .B(n516), .C(n515), .Y(n547) );
  NOR2xp33_ASAP7_75t_R U586 ( .A(n541), .B(n518), .Y(n521) );
  NAND2xp33_ASAP7_75t_R U587 ( .A(w_reg[3]), .B(in_reg[6]), .Y(n520) );
  MAJx2_ASAP7_75t_R U588 ( .A(n521), .B(n520), .C(n519), .Y(n546) );
  OAI211xp5_ASAP7_75t_R U589 ( .A1(n522), .A2(n624), .B(in_reg[3]), .C(
        w_reg[7]), .Y(n540) );
  AOI211xp5_ASAP7_75t_R U590 ( .A1(in_reg[3]), .A2(w_reg[7]), .B(n624), .C(
        n522), .Y(n539) );
  INVxp33_ASAP7_75t_R U591 ( .A(n539), .Y(n525) );
  NAND2xp33_ASAP7_75t_R U592 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n524) );
  NAND3xp33_ASAP7_75t_R U593 ( .A(n524), .B(n540), .C(n525), .Y(n523) );
  A2O1A1Ixp33_ASAP7_75t_R U594 ( .A1(n540), .A2(n525), .B(n524), .C(n523), .Y(
        n526) );
  INVxp33_ASAP7_75t_R U595 ( .A(n526), .Y(n548) );
  FAx1_ASAP7_75t_R U596 ( .A(n547), .B(n546), .CI(n548), .SN(n568) );
  INVxp33_ASAP7_75t_R U597 ( .A(n568), .Y(n531) );
  MAJIxp5_ASAP7_75t_R U598 ( .A(n529), .B(n528), .C(n527), .Y(n569) );
  INVxp33_ASAP7_75t_R U599 ( .A(n569), .Y(n530) );
  FAx1_ASAP7_75t_R U600 ( .A(n570), .B(n531), .CI(n530), .SN(n573) );
  HAxp5_ASAP7_75t_R U601 ( .A(n574), .B(n573), .SN(n532) );
  NOR2xp33_ASAP7_75t_R U602 ( .A(n533), .B(n532), .Y(n575) );
  AO21x1_ASAP7_75t_R U603 ( .A1(n533), .A2(n532), .B(n575), .Y(n356) );
  AO21x1_ASAP7_75t_R U604 ( .A1(n536), .A2(n535), .B(n534), .Y(n354) );
  AOI211xp5_ASAP7_75t_R U605 ( .A1(in_reg[6]), .A2(n538), .B(n541), .C(n537), 
        .Y(n549) );
  AOI31xp33_ASAP7_75t_R U606 ( .A1(in_reg[5]), .A2(w_reg[5]), .A3(n540), .B(
        n539), .Y(n550) );
  NAND3xp33_ASAP7_75t_R U607 ( .A(w_reg[4]), .B(in_reg[6]), .C(n541), .Y(n553)
         );
  OAI211xp5_ASAP7_75t_R U608 ( .A1(n624), .A2(n542), .B(in_reg[4]), .C(
        w_reg[7]), .Y(n556) );
  AOI211xp5_ASAP7_75t_R U609 ( .A1(in_reg[4]), .A2(w_reg[7]), .B(n624), .C(
        n542), .Y(n560) );
  AOI31xp33_ASAP7_75t_R U610 ( .A1(w_reg[5]), .A2(in_reg[6]), .A3(n556), .B(
        n560), .Y(n588) );
  OAI211xp5_ASAP7_75t_R U611 ( .A1(n623), .A2(n624), .B(w_reg[7]), .C(
        in_reg[5]), .Y(n591) );
  OAI211xp5_ASAP7_75t_R U612 ( .A1(n589), .A2(n542), .B(w_reg[6]), .C(
        in_reg[6]), .Y(n593) );
  NAND2xp33_ASAP7_75t_R U613 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n544) );
  NAND3xp33_ASAP7_75t_R U614 ( .A(n544), .B(n591), .C(n593), .Y(n543) );
  A2O1A1Ixp33_ASAP7_75t_R U615 ( .A1(n591), .A2(n593), .B(n544), .C(n543), .Y(
        n587) );
  HAxp5_ASAP7_75t_R U616 ( .A(n588), .B(n587), .SN(n597) );
  HAxp5_ASAP7_75t_R U617 ( .A(n598), .B(n597), .SN(n545) );
  INVxp33_ASAP7_75t_R U618 ( .A(n545), .Y(n586) );
  MAJIxp5_ASAP7_75t_R U619 ( .A(n548), .B(n547), .C(n546), .Y(n564) );
  INVxp33_ASAP7_75t_R U620 ( .A(n549), .Y(n554) );
  INVxp33_ASAP7_75t_R U621 ( .A(n550), .Y(n552) );
  NAND3xp33_ASAP7_75t_R U622 ( .A(n552), .B(n554), .C(n553), .Y(n551) );
  A2O1A1Ixp33_ASAP7_75t_R U623 ( .A1(n554), .A2(n553), .B(n552), .C(n551), .Y(
        n555) );
  INVxp33_ASAP7_75t_R U624 ( .A(n555), .Y(n563) );
  NAND2xp33_ASAP7_75t_R U625 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n559) );
  INVxp33_ASAP7_75t_R U626 ( .A(n556), .Y(n558) );
  OAI31xp33_ASAP7_75t_R U627 ( .A1(n560), .A2(n559), .A3(n558), .B(n557), .Y(
        n562) );
  INVxp33_ASAP7_75t_R U628 ( .A(n562), .Y(n561) );
  MAJIxp5_ASAP7_75t_R U629 ( .A(n564), .B(n563), .C(n561), .Y(n585) );
  HAxp5_ASAP7_75t_R U630 ( .A(n586), .B(n585), .SN(n583) );
  FAx1_ASAP7_75t_R U631 ( .A(n564), .B(n563), .CI(n562), .SN(n572) );
  MAJIxp5_ASAP7_75t_R U632 ( .A(n567), .B(n566), .C(n565), .Y(n571) );
  NAND2xp33_ASAP7_75t_R U633 ( .A(n572), .B(n571), .Y(n582) );
  NOR2xp33_ASAP7_75t_R U634 ( .A(n583), .B(n582), .Y(n584) );
  MAJIxp5_ASAP7_75t_R U635 ( .A(n570), .B(n569), .C(n568), .Y(n578) );
  HAxp5_ASAP7_75t_R U636 ( .A(n572), .B(n571), .SN(n577) );
  NOR2xp33_ASAP7_75t_R U637 ( .A(n578), .B(n577), .Y(n581) );
  NOR2xp33_ASAP7_75t_R U638 ( .A(n574), .B(n573), .Y(n576) );
  NOR2xp33_ASAP7_75t_R U639 ( .A(n576), .B(n575), .Y(n616) );
  INVxp33_ASAP7_75t_R U640 ( .A(n577), .Y(n580) );
  INVxp33_ASAP7_75t_R U641 ( .A(n578), .Y(n579) );
  HAxp5_ASAP7_75t_R U642 ( .A(n580), .B(n579), .SN(n615) );
  NOR2xp33_ASAP7_75t_R U643 ( .A(n616), .B(n615), .Y(n614) );
  NOR2xp33_ASAP7_75t_R U644 ( .A(n581), .B(n614), .Y(n607) );
  HAxp5_ASAP7_75t_R U645 ( .A(n583), .B(n582), .SN(n606) );
  NOR2xp33_ASAP7_75t_R U646 ( .A(n607), .B(n606), .Y(n605) );
  NOR2xp33_ASAP7_75t_R U647 ( .A(n584), .B(n605), .Y(n604) );
  OR2x2_ASAP7_75t_R U648 ( .A(n586), .B(n585), .Y(n618) );
  NOR2xp33_ASAP7_75t_R U649 ( .A(n588), .B(n587), .Y(n595) );
  NOR2xp33_ASAP7_75t_R U650 ( .A(n623), .B(n589), .Y(n590) );
  AOI31xp33_ASAP7_75t_R U651 ( .A1(w_reg[6]), .A2(in_reg[7]), .A3(n590), .B(
        n625), .Y(n622) );
  INVxp33_ASAP7_75t_R U652 ( .A(n591), .Y(n592) );
  AOI31xp33_ASAP7_75t_R U653 ( .A1(w_reg[5]), .A2(in_reg[7]), .A3(n593), .B(
        n592), .Y(n621) );
  XOR2xp5_ASAP7_75t_R U654 ( .A(n622), .B(n621), .Y(n594) );
  NAND2xp33_ASAP7_75t_R U655 ( .A(n595), .B(n594), .Y(n628) );
  NOR2xp33_ASAP7_75t_R U656 ( .A(n595), .B(n594), .Y(n600) );
  INVxp33_ASAP7_75t_R U657 ( .A(n600), .Y(n596) );
  NAND2xp33_ASAP7_75t_R U658 ( .A(n628), .B(n596), .Y(n617) );
  INVxp33_ASAP7_75t_R U659 ( .A(n597), .Y(n599) );
  NAND2xp33_ASAP7_75t_R U660 ( .A(n599), .B(n598), .Y(n601) );
  NOR2xp33_ASAP7_75t_R U661 ( .A(n600), .B(n601), .Y(n633) );
  A2O1A1Ixp33_ASAP7_75t_R U662 ( .A1(n601), .A2(n617), .B(n633), .C(n618), .Y(
        n602) );
  NOR2xp33_ASAP7_75t_R U663 ( .A(n604), .B(n603), .Y(n619) );
  AO21x1_ASAP7_75t_R U664 ( .A1(n604), .A2(n603), .B(n619), .Y(n353) );
  AO21x1_ASAP7_75t_R U665 ( .A1(n607), .A2(n606), .B(n605), .Y(n352) );
  AO21x1_ASAP7_75t_R U666 ( .A1(n610), .A2(n609), .B(n608), .Y(n351) );
  AO21x1_ASAP7_75t_R U667 ( .A1(n613), .A2(n612), .B(n611), .Y(n349) );
  AO21x1_ASAP7_75t_R U668 ( .A1(n616), .A2(n615), .B(n614), .Y(n348) );
  NOR2xp33_ASAP7_75t_R U669 ( .A(n618), .B(n617), .Y(n620) );
  NOR2xp33_ASAP7_75t_R U670 ( .A(n620), .B(n619), .Y(n630) );
  NAND2xp33_ASAP7_75t_R U671 ( .A(n622), .B(n621), .Y(n637) );
  NAND4xp25_ASAP7_75t_R U672 ( .A(in_reg[7]), .B(w_reg[7]), .C(n624), .D(n623), 
        .Y(n634) );
  A2O1A1Ixp33_ASAP7_75t_R U673 ( .A1(w_reg[7]), .A2(in_reg[7]), .B(n625), .C(
        n634), .Y(n636) );
  HAxp5_ASAP7_75t_R U674 ( .A(n626), .B(n628), .SN(n632) );
  HAxp5_ASAP7_75t_R U675 ( .A(n633), .B(n632), .SN(n629) );
  HAxp5_ASAP7_75t_R U676 ( .A(n630), .B(n629), .SN(n347) );
  INVxp33_ASAP7_75t_R U677 ( .A(n626), .Y(n627) );
  OAI211xp5_ASAP7_75t_R U678 ( .A1(n637), .A2(n636), .B(n635), .C(n634), .Y(
        n330) );
  AO21x1_ASAP7_75t_R U679 ( .A1(n640), .A2(n639), .B(n638), .Y(n329) );
  AO21x1_ASAP7_75t_R U680 ( .A1(n643), .A2(n642), .B(n641), .Y(n328) );
  AO21x1_ASAP7_75t_R U681 ( .A1(n648), .A2(n645), .B(n644), .Y(n327) );
  NOR2xp33_ASAP7_75t_R U682 ( .A(n647), .B(n646), .Y(n649) );
  A2O1A1Ixp33_ASAP7_75t_R U683 ( .A1(w_reg[0]), .A2(in_reg[1]), .B(n649), .C(
        n648), .Y(n326) );
endmodule

